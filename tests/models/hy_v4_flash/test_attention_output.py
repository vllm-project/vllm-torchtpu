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
"""Tests of the attention layer's output path after the MLA kernel."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

TOKENS, HEADS, LATENT, V_DIM, HIDDEN = 12, 4, 512, 256, 1024


def _mla(w_uv: torch.Tensor):
    """A `HyFlashMLA` as the class defines it (no `kv_shards`), holding only
    its value up-projection."""
    from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashMLA

    layer = HyFlashMLA.__new__(HyFlashMLA)
    nn.Module.__init__(layer)
    layer.W_UV = w_uv
    return layer


def test_up_project_applies_w_uv_per_head():
    from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashMLA

    gen = torch.Generator().manual_seed(0)
    out = torch.randn(TOKENS, HEADS, LATENT, generator=gen).bfloat16()
    w_uv = (torch.randn(HEADS, LATENT, V_DIM, generator=gen) / 16).bfloat16()

    got = HyFlashMLA.up_project(_mla(w_uv), out)

    want = torch.einsum("thl,hlv->thv", out.float(), w_uv.float()).bfloat16()
    assert got.shape == (TOKENS, HEADS * V_DIM)
    # One bf16 ulp: the bmm and the einsum may sum in different orders.
    torch.testing.assert_close(got, want.flatten(1), rtol=2**-7, atol=2**-7)


@pytest.mark.tpu_test
def test_fused_output_op_matches_the_unfused_math():
    from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashMLA
    from vllm_torchtpu.models.hy_v4_flash.ops.attention import mla_gated_output_op

    gen = torch.Generator().manual_seed(1)

    def randn(*shape, scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).bfloat16()

    tokens = 48
    attn = randn(tokens, HEADS, LATENT)
    x = randn(tokens, HIDDEN)
    w_uv = randn(HEADS, LATENT, V_DIM, scale=LATENT**-0.5)
    w_gate = randn(HEADS * V_DIM, HIDDEN, scale=HIDDEN**-0.5)
    w_o = randn(HIDDEN, HEADS * V_DIM, scale=(HEADS * V_DIM) ** -0.5)
    args = (attn, x, w_uv, w_gate, w_o)

    got = mla_gated_output_op()(*(a.to("tpu") for a in args)).cpu().float()

    # The layer's unfused path, with its linears' [out, in] weights.
    v = HyFlashMLA.up_project(_mla(w_uv), attn)
    gate = (x.float() @ w_gate.float().T).bfloat16()
    y = (v.float() * torch.sigmoid(gate.float())).bfloat16()
    want = (y.float() @ w_o.float().T).bfloat16().float()
    assert got.shape == want.shape
    # An intermediate rounded the other way, carried through o_proj.
    tol = 2.0**-6 * want.abs().max().item()
    torch.testing.assert_close(got, want, rtol=0, atol=tol)


def test_fused_paths_take_only_unquantized_linears():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_torchtpu.models.hy_v4_flash.attention import keeps_unquantized_weights

    bf16 = SimpleNamespace(quant_method=UnquantizedLinearMethod())
    # An FP8 linear (from the checkpoint or quantized on load) has another method.
    fp8 = SimpleNamespace(quant_method=object())
    assert keeps_unquantized_weights(bf16, bf16)
    assert not keeps_unquantized_weights(bf16, fp8)


@pytest.mark.parametrize(
    "reduce_results, fused, want_calls, want",
    [
        # The Pallas all-reduce runs the output and the all-reduce together.
        (True, "both", ["fused"], "both"),
        # It declines: the fused output kernel, then the all-reduce.
        (True, None, ["fused", "output", "all_reduce"], "reduced"),
        # o_proj does not reduce: the output kernel only.
        (False, "both", ["output"], "partial"),
    ],
)
def test_fused_output_reduces_in_one_kernel_where_it_can(
    monkeypatch, reduce_results, fused, want_calls, want
):
    from vllm_torchtpu.models.hy_v4_flash import attention, sequence_parallel

    calls = []
    weights = (torch.zeros(1), torch.zeros(2), torch.zeros(3))

    def gated_output_all_reduce(out, x, *got):
        assert all(a is b for a, b in zip(got, weights, strict=True))
        calls.append("fused")
        return fused

    def output_op(out, x, *got):
        assert all(a is b for a, b in zip(got, weights, strict=True))
        calls.append("output")
        return "partial"

    def all_reduce(t):
        assert t == "partial"
        calls.append("all_reduce")
        return "reduced"

    monkeypatch.setattr(attention, "gated_output_all_reduce", gated_output_all_reduce)
    # Unsplit streams: the block output is all-reduced.
    monkeypatch.setattr(
        sequence_parallel, "tensor_model_parallel_all_reduce", all_reduce
    )
    layer = SimpleNamespace(
        mla_attn=_mla(weights[0]),
        linear_gate=SimpleNamespace(weight=weights[1]),
        o_proj=SimpleNamespace(
            weight=weights[2], reduce_results=reduce_results, tp_size=8
        ),
        _output_op=output_op,
    )

    got = attention.HyFlashAttention._fused_gated_output(layer, "attn", "x")

    assert calls == want_calls
    assert got == want


@pytest.mark.parametrize(
    "fused, want_calls, want",
    [
        # The ring reduce-scatters the output in the kernel that computes it.
        ("scattered", ["fused"], "scattered"),
        # A step too small for that: the output kernel, then the ring.
        (None, ["fused", "output", "scatter"], "rows"),
    ],
)
def test_split_streams_reduce_scatter_the_output_in_one_kernel_where_it_pays(
    monkeypatch, fused, want_calls, want
):
    from vllm_torchtpu.models.hy_v4_flash import attention, sequence_parallel

    calls = []
    weights = (torch.zeros(1), torch.zeros(2), torch.zeros(3))

    def reduce_gated_output(out, x, *got):
        assert all(a is b for a, b in zip(got, weights, strict=True))
        calls.append("fused")
        return fused

    def output_op(out, x, *got):
        calls.append("output")
        return "partial"

    class Ring:
        def reduce_scatter(self, t):
            assert t == "partial"
            calls.append("scatter")
            return "rows"

    monkeypatch.setattr(sequence_parallel, "reduce_gated_output", reduce_gated_output)
    monkeypatch.setattr(sequence_parallel, "installed_pallas_all_reduce", Ring)
    layer = SimpleNamespace(
        mla_attn=_mla(weights[0]),
        linear_gate=SimpleNamespace(weight=weights[1]),
        o_proj=SimpleNamespace(weight=weights[2], reduce_results=True, tp_size=8),
        _output_op=output_op,
    )

    with sequence_parallel.rows(True):
        got = attention.HyFlashAttention._fused_gated_output(layer, "attn", "x")

    assert calls == want_calls
    assert got == want
