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
"""Unit tests for the Qwen4Exp TPU gated-residual hyper-connection layer."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from vllm.models.qwen4_exp.common.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)

from vllm_torchtpu.models.qwen4_exp.adapter.gated_residual import GatedResidualOps
from vllm_torchtpu.models.qwen4_exp.layers import gated_residual as gr_layer


def _make_config(
    *,
    hc_count: int = 4,
    hidden_size: int = 128,
    hc_lowrank: int = 16,
    hc_per_branch_norm: bool = True,
) -> HyperConnectionConfig:
    return HyperConnectionConfig(
        hc_count=hc_count,
        hidden_size=hidden_size,
        params_dtype=torch.bfloat16,
        hc_lowrank=hc_lowrank,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=hc_per_branch_norm,
    )


def _reference_ops(
    calls: list[str],
) -> GatedResidualOps:
    """Pure-PyTorch stand-in matching tokamax's gated_residual Pallas contract."""

    def _norm(
        x: torch.Tensor, w_norm: torch.Tensor, hc_count: int, eps: float
    ) -> torch.Tensor:
        tokens, hc_hidden = x.shape
        hidden = hc_hidden // hc_count
        xf = x.float().reshape(tokens, hc_count, hidden)
        var = xf.square().mean(dim=-1, keepdim=True)
        normed = (xf * torch.rsqrt(var + eps)).reshape(tokens, hc_hidden)
        return (normed * w_norm).to(torch.bfloat16)

    def _mix_common(
        x: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up_t: torch.Tensor,
        hc_count: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert x.dtype == torch.bfloat16
        assert w_norm.dtype == torch.float32
        assert w_down.dtype == torch.bfloat16
        assert w_up_t.dtype == torch.bfloat16
        assert w_up_t.shape == w_down.shape
        tokens, hc_hidden = x.shape
        hidden = hc_hidden // hc_count
        x_norm = _norm(x, w_norm, hc_count, eps)
        down = F.silu((x_norm.float() @ w_down.float().T) / hc_count).to(torch.bfloat16)
        up = down.float() @ w_up_t.float()
        gate = torch.sigmoid(up).reshape(tokens, hc_count, hidden)
        block_in = (gate * x_norm.float().reshape(tokens, hc_count, hidden)).mean(dim=1)
        return block_in.to(torch.bfloat16), x_norm

    def mix(
        x: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up_t: torch.Tensor,
        w_inject: torch.Tensor,
        hc_count: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append("mix")
        assert w_inject.dtype == torch.bfloat16
        block_in, x_norm = _mix_common(x, w_norm, w_down, w_up_t, hc_count, eps)
        inj = 2.0 * torch.sigmoid((x_norm.float() @ w_inject.float().T) / hc_count)
        return block_in, inj.float()

    def mix_no_inject(
        x: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up_t: torch.Tensor,
        hc_count: int,
        eps: float,
    ) -> torch.Tensor:
        calls.append("mix_no_inject")
        block_in, _ = _mix_common(x, w_norm, w_down, w_up_t, hc_count, eps)
        return block_in

    def combine(
        block_output: torch.Tensor,
        x: torch.Tensor,
        inject_weight: torch.Tensor,
    ) -> torch.Tensor:
        calls.append("combine")
        assert block_output.dtype == torch.bfloat16
        assert x.dtype == torch.bfloat16
        assert inject_weight.dtype == torch.float32
        tokens, hidden = block_output.shape
        hc_count = inject_weight.shape[-1]
        res = x.float().reshape(tokens, hc_count, hidden)
        out = res + block_output.float().unsqueeze(1) * inject_weight.unsqueeze(-1)
        return out.reshape(tokens, hc_count * hidden).to(torch.bfloat16)

    return GatedResidualOps(mix=mix, mix_no_inject=mix_no_inject, combine=combine)


@pytest.mark.parametrize("use_combine", [True, False])
def test_state_dict_and_param_names_match_upstream(
    monkeypatch: pytest.MonkeyPatch, use_combine: bool
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        gr_layer, "load_gated_residual_ops", lambda: _reference_ops(calls)
    )
    cfg = _make_config()
    ref = GatedResidual(cfg, use_combine=use_combine)
    tpu = gr_layer.TpuGatedResidual(cfg, use_combine=use_combine)
    tpu.process_weights_after_loading()

    assert [n for n, _ in tpu.named_parameters()] == [
        n for n, _ in ref.named_parameters()
    ]
    assert list(tpu.state_dict().keys()) == list(ref.state_dict().keys())
    assert tpu._w_norm is not None
    assert tpu._w_up_t is not None
    assert tpu._w_norm.shape == (1, cfg.hc_count * cfg.hidden_size)
    assert tpu._w_norm.dtype == torch.float32
    torch.testing.assert_close(
        tpu._w_norm, (tpu.hc_norm.weight.float() + 1.0).reshape(1, -1)
    )
    torch.testing.assert_close(
        tpu._w_up_t, tpu.input_mix_weight_up.weight.transpose(0, 1).to(torch.bfloat16)
    )


@pytest.mark.parametrize("use_combine", [True, False])
def test_cpu_fallback_matches_upstream_exactly(use_combine: bool) -> None:
    gen = torch.Generator().manual_seed(0)
    cfg = _make_config()
    ref = GatedResidual(cfg, use_combine=use_combine)
    tpu = gr_layer.TpuGatedResidual(cfg, use_combine=use_combine)
    tpu.load_state_dict(ref.state_dict())

    x = torch.randn(
        (8, cfg.hc_count * cfg.hidden_size), generator=gen, dtype=torch.bfloat16
    )
    got_in, got_res = tpu.mix(x)
    ref_in, ref_res = ref.mix(x)
    torch.testing.assert_close(got_in, ref_in, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_res[1], ref_res[1], rtol=0.0, atol=0.0)
    if use_combine:
        blk = torch.randn((8, cfg.hidden_size), generator=gen, dtype=torch.bfloat16)
        torch.testing.assert_close(
            tpu.combine(blk, got_res), ref.combine(blk, ref_res), rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("num_tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("use_combine", [True, False])
def test_tpu_dispatch_parity_and_sp_slice(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int, use_combine: bool
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        gr_layer, "load_gated_residual_ops", lambda: _reference_ops(calls)
    )
    monkeypatch.setattr(gr_layer, "_is_tpu_tensor", lambda _t: True)

    gen = torch.Generator().manual_seed(42 + num_tokens)
    cfg = _make_config()
    ref = GatedResidual(cfg, use_combine=use_combine)
    tpu = gr_layer.TpuGatedResidual(cfg, use_combine=use_combine)
    tpu.load_state_dict(ref.state_dict())
    gr_layer.finalize_gated_residuals(tpu)

    x = torch.randn(
        (num_tokens, cfg.hc_count * cfg.hidden_size),
        generator=gen,
        dtype=torch.bfloat16,
    )
    got_in, got_res = tpu.mix(x)
    ref_in, ref_res = ref.mix(x)
    torch.testing.assert_close(got_in, ref_in, rtol=1e-2, atol=2e-2)

    if use_combine:
        assert calls == ["mix"]
        assert got_res[1].shape == (num_tokens, cfg.hc_count)
        assert got_res[1].dtype == torch.float32
        blk = torch.randn(
            (num_tokens, cfg.hidden_size), generator=gen, dtype=torch.bfloat16
        )
        got_out = tpu.combine(blk, got_res)
        ref_out = ref.combine(blk, ref_res)
        torch.testing.assert_close(got_out, ref_out, rtol=1e-2, atol=3e-2)
        assert calls == ["mix", "combine"]
        if num_tokens >= 2:
            # Verify dim-0 sharding (enable_hc_sp) between mix and combine.
            half = num_tokens // 2
            shard_res = (got_res[0][:half], got_res[1][:half])
            torch.testing.assert_close(
                tpu.combine(blk[:half], shard_res),
                ref_out[:half],
                rtol=1e-2,
                atol=3e-2,
            )
    else:
        assert calls == ["mix_no_inject"]


@pytest.mark.parametrize(
    ("kwargs", "shape", "dtype"),
    [
        ({"hidden_size": 64}, (4, 256), torch.bfloat16),
        ({"hc_lowrank": 8}, (4, 512), torch.bfloat16),
        ({"hc_per_branch_norm": False}, (4, 512), torch.bfloat16),
        ({}, (4, 512), torch.float32),
        ({}, (2, 2, 512), torch.bfloat16),
        ({}, (0, 512), torch.bfloat16),
    ],
)
def test_ineligible_inputs_fall_back_to_upstream(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, object],
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        gr_layer, "load_gated_residual_ops", lambda: _reference_ops(calls)
    )
    monkeypatch.setattr(gr_layer, "_is_tpu_tensor", lambda _t: True)

    cfg = _make_config(**kwargs)  # type: ignore[arg-type]
    ref = GatedResidual(cfg).to(dtype)
    tpu = gr_layer.TpuGatedResidual(cfg).to(dtype)
    tpu.load_state_dict(ref.state_dict())
    tpu.process_weights_after_loading()

    x = torch.randn(shape, dtype=dtype)
    got_in, got_res = tpu.mix(x)
    ref_in, ref_res = ref.mix(x)
    torch.testing.assert_close(got_in, ref_in, rtol=0.0, atol=0.0)
    blk = torch.randn((*shape[:-1], cfg.hidden_size), dtype=dtype)
    torch.testing.assert_close(
        tpu.combine(blk, got_res), ref.combine(blk, ref_res), rtol=0.0, atol=0.0
    )
    assert calls == []
