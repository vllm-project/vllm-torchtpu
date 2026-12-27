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
"""local_e4m3_rows (models/minimax_m3/experimental/model.py): a TP 1 layer
hands attention and the FFN the e4m3 rows an SP step's e4m3 gathers carry
(`_norm_gather` with e4m3_out), bit for bit; the profiles arm it on the
pipeline prefill only."""

import pytest
import torch
from torch import nn

from vllm_torchtpu.models.minimax_m3.experimental import model as mm3
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.profiles import PROFILES

HIDDEN = 64


class _Norm(nn.Module):
    """RMSNorm with vLLM's (x, residual) -> (normed, x + residual) form."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, HIDDEN))
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        if residual is not None:
            x = x + residual
            residual = x
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        y = (y * self.weight).to(torch.bfloat16)
        return y if residual is None else (y, residual)


class _Capture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen = []

    def forward(self, *args):
        x = args[-1] if not isinstance(args[-1], dict) else args[-2]
        self.seen.append(x)
        rows = x if not isinstance(x, tuple) else (x[0].float() * x[1])
        return rows.to(torch.bfloat16)


def _layer(tp_size: int = 1) -> mm3.MiniMaxM3DecoderLayer:
    layer = mm3.MiniMaxM3DecoderLayer.__new__(mm3.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.tp_size = tp_size
    layer.is_moe_layer = True
    layer.input_layernorm = _Norm()
    layer.post_attention_layernorm = _Norm()
    layer.self_attn = _Capture()
    layer.block_sparse_moe = _Capture()
    return layer


@pytest.fixture(autouse=True)
def _plan(monkeypatch):
    model_plan.reset_for_test()
    monkeypatch.setattr(mm3.mega_moe, "applies", lambda *a, **k: False)
    yield
    model_plan.reset_for_test()


def _forward(layer, rows: int):
    torch.manual_seed(0)
    x = (torch.randn(rows, HIDDEN) * 3).to(torch.bfloat16)
    residual = torch.randn(rows, HIDDEN).to(torch.bfloat16)
    layer.forward(torch.arange(rows), x, residual)
    return x, residual


def _sp_rows(norm, x, residual, monkeypatch):
    """The e4m3 rows `_norm_gather` gathers for (x, residual) on a group of
    one rank (the gather passes the shard's rows through)."""
    monkeypatch.setattr(mm3, "_gather_rows_e4m3", lambda q, s: (q, s))
    model_plan.pin_value("sp_fused_norm", False, monkeypatch)
    sp = mm3.MiniMaxM3DecoderLayer.__new__(mm3.MiniMaxM3DecoderLayer)
    nn.Module.__init__(sp)
    _, rows = sp._norm_gather(
        lambda s: norm(s), residual, x, fp8=True, e4m3_out=True
    )
    return rows


def test_armed_tp1_rows_match_sp_gather_bits(monkeypatch):
    model_plan.pin_value("local_e4m3_rows", True, monkeypatch)
    layer = _layer()
    x, residual = _forward(layer, 32)
    (q, scale), = layer.self_attn.seen
    assert q.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
    q_sp, scale_sp = _sp_rows(layer.input_layernorm, x, residual, monkeypatch)
    assert torch.equal(q.view(torch.uint8), q_sp.view(torch.uint8))
    assert torch.equal(scale, scale_sp)
    (q2, scale2), = layer.block_sparse_moe.seen
    attn_out = (q.float() * scale).to(torch.bfloat16)
    normed, _ = layer.post_attention_layernorm(attn_out, x + residual)
    q2_ref, scale2_ref = mm3._quantize_rows(normed)
    assert torch.equal(q2.view(torch.uint8), q2_ref.view(torch.uint8))
    assert torch.equal(scale2, scale2_ref)


@pytest.mark.parametrize(
    "pin, tp_size, rows",
    [(False, 1, 32), (True, 8, 32)],
    ids=["off", "tp8"],
)
def test_unarmed_layer_keeps_bf16_rows(monkeypatch, pin, tp_size, rows):
    model_plan.pin_value("local_e4m3_rows", pin, monkeypatch)
    layer = _layer(tp_size)
    _forward(layer, rows)
    for seen in (layer.self_attn.seen, layer.block_sparse_moe.seen):
        (x,) = seen
        assert isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16


@pytest.mark.parametrize("rows", [2, 8, 4096])
def test_armed_at_any_token_count(monkeypatch, rows):
    """No branch on the token count: every shape-variant trace takes the
    same path, so their subgraph input lists match."""
    model_plan.pin_value("local_e4m3_rows", True, monkeypatch)
    layer = _layer()
    assert layer._local_e4m3(torch.zeros(rows, 8, dtype=torch.bfloat16))


def test_profiles_arm_pipeline_prefill_only():
    for name, profile in PROFILES.items():
        pipeline = profile["pp_layer_partition"] != ("none",)
        # the -bf16rows pipeline profile is the numerics control
        want = ("on",) if pipeline and not name.endswith("-bf16rows") else ("off",)
        assert profile["local_e4m3_rows"] == want, name
