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
"""Exercise folded GLM stages on CPU with small deterministic decoder layers."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config.compilation import CompilationMode
from vllm.sequence import IntermediateTensors

from scripts.glm54_bench.prepare import build_config
from vllm_torchtpu.models.vllm.glm_loop import model


class _Norm(nn.Module):
    def forward(self, x, residual=None):
        if residual is None:
            return x
        return x + residual, x + residual


class _Attention(nn.Module):
    def __init__(self, *, topk_indices_buffer, anchor=False, **kwargs):
        super().__init__()
        self.table = topk_indices_buffer
        self.anchor = anchor

    def forward(self, positions, hidden, *args):
        rows = self.table[: hidden.shape[0]]
        if self.anchor:
            rows.copy_(positions[:, None] + self.anchor)
        return rows[:, :1].float() / 100


class _Source(model.GlmLoopLaterCycleDecoderLayer):
    def __init__(self, *, config, prefix, topk_indices_buffer, **kwargs):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.routed_scaling_factor = 1.0
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.self_attn = _Attention(
            topk_indices_buffer=topk_indices_buffer,
            anchor=self.layer_idx + 1
            if config.index_topk_pattern[self.layer_idx] == "F"
            else 0,
        )
        self.input_layernorm = _Norm()
        self.post_attention_layernorm = _Norm()
        self.mlp = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.constant_(self.mlp.weight, 0.01)


@pytest.fixture
def stage(monkeypatch, request):
    full = getattr(request, "param", False)
    pp = SimpleNamespace()
    monkeypatch.setattr(model, "get_pp_group", lambda: pp)
    monkeypatch.setattr(model, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(model, "DeepseekV2DecoderLayer", _Source)
    monkeypatch.setattr(model, "DeepseekV2MLAAttention", _Attention)
    monkeypatch.setattr(model, "GlmLoopLaterCycleMLAAttention", _Attention)
    monkeypatch.setattr(model, "RMSNorm", lambda *a, **k: _Norm())
    for name in ("VocabParallelEmbedding", "ParallelLMHead", "LogitsProcessor"):
        monkeypatch.setattr(model, name, nn.Identity)

    def make_layers(count, layer_fn, prefix):
        bounds = (0, 26, 54, 82, 106) if full else (0, 4, 8, 16, 18)
        if pp.world_size == 1:
            bounds = (0, count)
        start, end = bounds[pp.rank_in_group : pp.rank_in_group + 2]
        return (
            start,
            end,
            nn.ModuleList(
                layer_fn(prefix=f"{prefix}.{i}")
                if start <= i < end
                else model.PPMissingLayer()
                for i in range(count)
            ),
        )

    monkeypatch.setattr(model, "make_layers", make_layers)

    def build(rank, size=4):
        pp.rank_in_group, pp.world_size = rank, size
        pp.is_first_rank, pp.is_last_rank = rank == 0, rank == size - 1
        cfg = SimpleNamespace(**build_config(full=full))
        cfg.hidden_size, cfg.rms_norm_eps = 4, 1e-6
        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=cfg),
            quant_config=None,
            parallel_config=SimpleNamespace(
                eplb_config=SimpleNamespace(num_redundant_experts=0)
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        )
        lm = model.GlmLoopForCausalLM(vllm_config=config)
        for i, gate in enumerate(lm.model.loop_damp_gates):
            nn.init.constant_(gate.weight, 0.1)
            nn.init.constant_(gate.bias, i - 0.5)
        return lm

    return build


def test_pp4_local_layers_and_topk(stage):
    for rank, slots in enumerate(
        ((0, 1, 2, 3), (4, 5, 10, 11), (6, 7, 8, 9, 12, 13, 14, 15), (16, 17))
    ):
        lm = stage(rank)
        layers = lm.model.layers
        assert len(layers) == 18
        assert (
            tuple(
                i
                for i, layer in enumerate(layers)
                if not isinstance(layer, model.PPMissingLayer)
            )
            == slots
        )
        assert tuple(layers[i].layer_idx for i in slots) == slots
        if rank in (1, 2):
            assert lm.model.prefix != lm.second_phase.prefix
            assert not list(lm.second_phase.parameters())
            for slot in slots[len(slots) // 2 :]:
                assert layers[slot].mlp is layers[slot - 6].mlp
                assert layers[slot].self_attn.table is layers[slot - 6].self_attn.table
        if rank == 2:
            for i in (6, 7, 12, 13):
                assert layers[i].self_attn.table is lm.model.topk_indices_buffer
            assert layers[8].self_attn.table is not lm.model.topk_indices_buffer


def _pack(x, gate=None):
    data = dict(hidden_states=x, residual=torch.zeros_like(x))
    if gate is not None:
        data.update(cycle_input=gate["cycle_input"], beta=gate["beta"])
    return IntermediateTensors(data)


def _sum(out):
    return out["hidden_states"] + out["residual"]


@pytest.mark.parametrize(
    ("stage", "anchor"), [(False, 4), (True, 38)], indirect=["stage"]
)
@torch.no_grad()
def test_pp4_folded_forward_matches_pp1(stage, anchor):
    pos = torch.arange(7)
    x = torch.arange(28).reshape(7, 4).float() / 10
    expected = stage(0, 1)(None, pos, inputs_embeds=x)
    inputs = stage(0)(None, pos, inputs_embeds=x)
    first, second = stage(1), stage(2)
    # Profile runs compile both phases without a remote peer.
    first(None, pos, inputs)
    second.model.topk_indices_buffer.fill_(-1)
    second(None, pos, inputs)
    sent = {}

    def exchange1(out):
        top = out["boundary_topk"]
        assert top.shape == (7, 2048)
        torch.testing.assert_close(top[:, 0], (pos + anchor + 1).int())
        assert top.data_ptr() != first.model.pp4_boundary_topk.data_ptr()
        second.model.topk_indices_buffer[:7].copy_(top)
        sent["inputs"] = _pack(_sum(out))
        sent["return"] = second.model(None, pos, sent["inputs"])
        return _pack(_sum(sent["return"]), out)

    repeat = first(None, pos, inputs, loop_exchange=exchange1)

    def exchange2(out):
        # Replay this visit to exercise the outer stage-2 exchange callback.
        torch.testing.assert_close(_sum(out), _sum(sent["return"]))
        return _pack(_sum(repeat), repeat)

    final = second(None, pos, sent["inputs"], loop_exchange=exchange2)
    assert set(final.tensors) == {"hidden_states", "residual"}
    assert torch.count_nonzero(final["residual"]) == 0
    torch.testing.assert_close(stage(3)(None, pos, final), expected)


def test_nested_gate_checkpoint(stage):
    gate = torch.ones(1)
    weights = list(
        stage(1)._remap_checkpoint_weights(
            [
                ("model.language_model.loop_region_gate_1_0.weight", gate),
                ("model.language_model.loop_region_gate_1_1.bias", gate),
            ]
        )
    )
    assert weights == [
        ("model.loop_damp_gates.0.weight", gate),
        ("model.loop_damp_gates.1.bias", gate),
    ]


@pytest.mark.parametrize("stage", [False, True], indirect=["stage"])
@torch.no_grad()
def test_pp4_pingpong_interleaved_matches_pp1(stage):
    """Two interleaved microbatches with different row counts match PP1 exactly."""
    pos_a = torch.arange(7)
    x_a = torch.arange(28).reshape(7, 4).float() / 10
    pos_b = torch.arange(10, 15)
    x_b = (torch.arange(20).reshape(5, 4).float() + 3.0) / 10

    pp1 = stage(0, 1)
    expected_a = pp1(None, pos_a, inputs_embeds=x_a)
    expected_b = pp1(None, pos_b, inputs_embeds=x_b)

    s0 = stage(0)
    in_a = s0(None, pos_a, inputs_embeds=x_a)
    in_b = s0(None, pos_b, inputs_embeds=x_b)
    s1, s2 = stage(1), stage(2)

    # Beat 0: 1a(A)
    out_1a_a, saved_1a_a = s1.forward_pp4_phase0(None, pos_a, in_a)
    assert out_1a_a["boundary_topk"].data_ptr() != saved_1a_a[-1].data_ptr()

    # Beat 1: 2a(A) || 1a(B) (overwrites s1 anchor buffers with B!)
    btopk_a = out_1a_a["boundary_topk"].clone()
    s2.model.topk_indices_buffer[:7].copy_(btopk_a)
    out_2a_a, saved_2a_a = s2.forward_pp4_phase0(None, pos_a, _pack(_sum(out_1a_a)))

    out_1a_b, saved_1a_b = s1.forward_pp4_phase0(None, pos_b, in_b)

    # Beat 2: 1b(A) || 2a(B) (overwrites s2 boundary & anchor buffers with B!)
    s1.model.restore_pp4_topk(saved_1a_a, 7)
    out_1b_a = s1.forward_pp4_phase1(pos_a, _pack(_sum(out_2a_a), out_1a_a))

    btopk_b = out_1a_b["boundary_topk"].clone()
    s2.model.topk_indices_buffer[:5].copy_(btopk_b)
    out_2a_b, saved_2a_b = s2.forward_pp4_phase0(None, pos_b, _pack(_sum(out_1a_b)))

    # Beat 3: 2b(A) || 1b(B)
    s2.model.restore_pp4_topk(saved_2a_a, 7, boundary_topk=btopk_a)
    out_2b_a = s2.forward_pp4_phase1(pos_a, _pack(_sum(out_1b_a), out_1b_a))

    s1.model.restore_pp4_topk(saved_1a_b, 5)
    out_1b_b = s1.forward_pp4_phase1(pos_b, _pack(_sum(out_2a_b), out_1a_b))

    # Drain: 2b(B)
    s2.model.restore_pp4_topk(saved_2a_b, 5, boundary_topk=btopk_b)
    out_2b_b = s2.forward_pp4_phase1(pos_b, _pack(_sum(out_1b_b), out_1b_b))

    s3 = stage(3)
    torch.testing.assert_close(s3(None, pos_a, out_2b_a), expected_a)
    torch.testing.assert_close(s3(None, pos_b, out_2b_b), expected_b)
