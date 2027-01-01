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
"""Tests for MXU permutation GPT-J RoPE and MLA einsum projections."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

from vllm_torchtpu import rope_in_graph


def _make_fake_rope(
    *,
    max_pos: int = 2048,
    rotary_dim: int = 64,
    is_neox_style: bool = False,
    device: str = "cpu",
) -> SimpleNamespace:
    gen = torch.Generator().manual_seed(11)
    cache = torch.randn((max_pos, rotary_dim), generator=gen, dtype=torch.bfloat16)
    if device != "cpu":
        cache = cache.to(device)
    return SimpleNamespace(
        rotary_dim=rotary_dim,
        is_neox_style=is_neox_style,
        cos_sin_cache=cache,
        _match_cos_sin_cache_dtype=lambda x: cache.to(x.dtype),
    )


def test_extract_rotary_cos_sin_table_and_guards() -> None:
    rope = _make_fake_rope(rotary_dim=64, is_neox_style=False)
    pos = torch.arange(16, dtype=torch.int64)
    ref = torch.zeros((16, 32, 128), dtype=torch.bfloat16)

    out = rope_in_graph.extract_rotary_cos_sin(rope, pos, ref)
    assert out is not None
    cos, sin, is_neox = out
    assert cos.shape == (16, 32) and sin.shape == (16, 32)
    assert cos.dtype == torch.bfloat16 and is_neox is False

    # 2-D positions (M-RoPE) or None return None.
    assert rope_in_graph.extract_rotary_cos_sin(rope, pos.view(2, 8), ref) is None
    assert rope_in_graph.extract_rotary_cos_sin(None, pos, ref) is None


@pytest.mark.parametrize("head_size,rotary_dim", [(64, 64), (128, 64)])
def test_mxu_gptj_rope_matches_upstream_on_cpu(head_size: int, rotary_dim: int) -> None:
    gen = torch.Generator().manual_seed(7)
    t, h = 16, 8
    x = torch.randn((t, h, head_size), generator=gen, dtype=torch.bfloat16)
    cos = torch.randn((t, rotary_dim // 2), generator=gen, dtype=torch.bfloat16)
    sin = torch.randn((t, rotary_dim // 2), generator=gen, dtype=torch.bfloat16)

    ref_rot = ApplyRotaryEmb.forward_static(
        x[..., :rotary_dim], cos, sin, is_neox_style=False, enable_fp32_compute=True
    )
    ref = (
        ref_rot
        if rotary_dim == head_size
        else torch.cat((ref_rot, x[..., rotary_dim:]), dim=-1)
    )
    got = rope_in_graph._rotate_gptj_fp32_mxu(
        x, cos, sin, num_tokens=t, head_size=head_size, rotary_dim=rotary_dim
    )
    assert torch.equal(got, ref)


@pytest.mark.parametrize("with_scale", [False, True])
def test_mla_einsum_matches_bmm_with_and_without_scales(with_scale: bool) -> None:
    gen = torch.Generator().manual_seed(3)
    t, h, d_nope, kv_rank, v_dim = 16, 8, 192, 512, 128
    q_nope = torch.randn((t, h, d_nope), generator=gen, dtype=torch.bfloat16)
    w_uk = torch.randn((h, d_nope, kv_rank), generator=gen, dtype=torch.bfloat16)
    w_uk_scale = (
        torch.rand((h, 1, kv_rank), generator=gen, dtype=torch.bfloat16)
        if with_scale
        else None
    )

    ref_uk = torch.bmm(q_nope.transpose(0, 1), w_uk)
    if w_uk_scale is not None:
        ref_uk = ref_uk * w_uk_scale
    ref_uk = ref_uk.transpose(0, 1)

    got_uk = torch.einsum("thd,hdk->thk", q_nope, w_uk)
    if w_uk_scale is not None:
        got_uk = got_uk * w_uk_scale.transpose(0, 1)
    torch.testing.assert_close(got_uk, ref_uk, atol=1e-2, rtol=1e-2)

    attn_out = torch.randn((t, h, kv_rank), generator=gen, dtype=torch.bfloat16)
    w_uv = torch.randn((h, kv_rank, v_dim), generator=gen, dtype=torch.bfloat16)
    w_uv_scale = (
        torch.rand((h, 1, v_dim), generator=gen, dtype=torch.bfloat16)
        if with_scale
        else None
    )

    ref_uv = torch.bmm(attn_out.transpose(0, 1), w_uv)
    if w_uv_scale is not None:
        ref_uv = ref_uv * w_uv_scale
    ref_uv = ref_uv.transpose(0, 1).reshape(t, h * v_dim)

    got_uv = torch.einsum("thk,hkd->thd", attn_out, w_uv)
    if w_uv_scale is not None:
        got_uv = got_uv * w_uv_scale.transpose(0, 1)
    got_uv = got_uv.reshape(t, h * v_dim)
    torch.testing.assert_close(got_uv, ref_uv, atol=1e-2, rtol=1e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,num_heads,head_size,rotary_dim",
    [
        (48, 1, 64, 64),
        (1024, 1, 64, 64),
        (1024, 1, 128, 64),
        (48, 64, 64, 64),
        (1024, 64, 64, 64),
        (48, 32, 128, 64),
        (1024, 32, 128, 64),
    ],
)
def test_mxu_gptj_rope_bit_exact_on_tpu(
    num_tokens: int, num_heads: int, head_size: int, rotary_dim: int
) -> None:
    gen = torch.Generator().manual_seed(29)
    x_cpu = (torch.randn((num_tokens, num_heads, head_size), generator=gen) * 2.0).to(
        torch.bfloat16
    )
    cos_cpu = torch.randn(
        (num_tokens, rotary_dim // 2), generator=gen, dtype=torch.bfloat16
    )
    sin_cpu = torch.randn(
        (num_tokens, rotary_dim // 2), generator=gen, dtype=torch.bfloat16
    )

    ref_rot = ApplyRotaryEmb.forward_static(
        x_cpu[..., :rotary_dim],
        cos_cpu,
        sin_cpu,
        is_neox_style=False,
        enable_fp32_compute=True,
    )
    ref = (
        ref_rot
        if rotary_dim == head_size
        else torch.cat((ref_rot, x_cpu[..., rotary_dim:]), dim=-1)
    )

    got_tpu = rope_in_graph.rotate_fp32(
        x_cpu.to("tpu"),
        cos_cpu.to("tpu"),
        sin_cpu.to("tpu"),
        num_tokens=num_tokens,
        head_size=head_size,
        rotary_dim=rotary_dim,
        is_neox_style=False,
    )
    assert torch.equal(got_tpu.cpu(), ref)


@pytest.mark.tpu_test
@pytest.mark.parametrize("head_size", [64, 128])
def test_single_head_kpe_bitcast_rope_compiles_bit_exact(head_size: int) -> None:
    gen = torch.Generator().manual_seed(31 + head_size)
    num_tokens, rotary_dim = 1024, 64
    x_cpu = (torch.randn((num_tokens, 1, head_size), generator=gen) * 2.0).to(
        torch.bfloat16
    )
    cos_cpu = torch.randn(
        (num_tokens, rotary_dim // 2), generator=gen, dtype=torch.bfloat16
    )
    sin_cpu = torch.randn(
        (num_tokens, rotary_dim // 2), generator=gen, dtype=torch.bfloat16
    )
    ref_rot = ApplyRotaryEmb.forward_static(
        x_cpu[..., :rotary_dim],
        cos_cpu,
        sin_cpu,
        is_neox_style=False,
        enable_fp32_compute=True,
    )
    ref = (
        ref_rot
        if rotary_dim == head_size
        else torch.cat((ref_rot, x_cpu[..., rotary_dim:]), dim=-1)
    )

    def _run(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return rope_in_graph.rotate_fp32(
            x,
            cos,
            sin,
            num_tokens=num_tokens,
            head_size=head_size,
            rotary_dim=rotary_dim,
            is_neox_style=False,
        )

    compiled = torch.compile(_run, backend="tpu", dynamic=False)
    got = compiled(x_cpu.to("tpu"), cos_cpu.to("tpu"), sin_cpu.to("tpu"))
    assert torch.equal(got.cpu(), ref)
