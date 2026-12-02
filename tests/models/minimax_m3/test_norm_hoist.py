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
"""TPU_MINIMAX_M3_NORM_WEIGHT_HOIST (`minimax_m3.norm_hoist`): the hoisted
Gemma RMSNorm forward and q/k norm table give the same bits as the per-call
``weight.float() + 1.0`` forms, and a weight change after hoisting is not
seen (positive control: the buffer is really what the forward reads)."""

import types

import pytest
import torch
from torch import nn


@pytest.fixture
def cpu_config():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _norm(hidden, seed):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    norm = GemmaRMSNorm(hidden, eps=1e-6)
    g = torch.Generator().manual_seed(seed)
    norm.weight.data = (torch.randn(hidden, generator=g) * 0.3).to(torch.bfloat16)
    return norm


@pytest.mark.parametrize("rows", [8, 96])
def test_gemma_norm_hoist_bitwise(cpu_config, rows):
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    hidden = 256
    ref = _norm(hidden, 1)
    hot = _norm(hidden, 1)
    root = nn.Module()
    root.a = hot
    assert norm_hoist.hoist(root) == 1
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, hidden, generator=g).to(torch.bfloat16) * 3
    r = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
    assert torch.equal(ref(x).view(torch.int16), hot(x).view(torch.int16))
    (o1, s1), (o2, s2) = ref(x, r), hot(x, r)
    assert torch.equal(o1.view(torch.int16), o2.view(torch.int16))
    assert torch.equal(s1.view(torch.int16), s2.view(torch.int16))
    assert torch.equal(norm_hoist.gemma_weight(hot), ref.weight.float() + 1.0)
    # Positive control: the hoisted forward reads the buffer, not the weight.
    hot.weight.data.zero_()
    assert torch.equal(hot(x).view(torch.int16), ref(x).view(torch.int16))
    assert not torch.equal(norm_hoist.gemma_weight(ref), torch.ones(hidden))


def test_qk_norm_table_matches_inline(cpu_config):
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.attention import norm_rope_heads

    heads, kv_heads, dim = 8, 1, 128
    norms = tuple(_norm(dim, s) for s in (2, 3, 4, 5))
    rope = types.SimpleNamespace(
        is_neox_style=True,
        head_size=dim,
        _match_cos_sin_cache_dtype=lambda qkv: torch.zeros(64, dim),
    )
    pos = torch.zeros(4, dtype=torch.long)
    op = lambda qkv, cos_sin, weight: weight  # noqa: E731
    inline = norm_rope_heads(None, pos, heads, kv_heads, dim, norms, rope, op)
    table = norm_hoist.qk_norm_table(norms, heads, kv_heads, dim)
    given = norm_rope_heads(None, pos, heads, kv_heads, dim, norms, rope, op, table)
    assert inline.dtype == torch.float32 and inline.shape == (heads + 2 * kv_heads + 1, dim)
    assert torch.equal(inline, table) and given is table


def _cast_norm_forward(norm, w, min_rows, weight_of):
    """The decoder layer's input-norm branch under TPU_MINIMAX_M3_FP8_CAST_NORM:
    e4m3 fused add + norm from ``min_rows`` rows, the norm module below."""
    from vllm_torchtpu.models.minimax_m3 import quant

    def fn(x, r):
        if x.shape[0] >= min_rows:
            h, r = quant.fused_add_rms_norm_e4m3(x, r, weight_of(norm), norm.variance_epsilon)
        else:
            h, r = norm(x, r)
        return h.float() @ w, r

    return fn


def test_cast_norm_reads_hoisted_weight(cpu_config):
    """TPU_MINIMAX_M3_FP8_CAST_NORM with the hoist: buckets on both sides of
    TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS give the region the same inputs (the
    hoisted FP32 buffer), and the e4m3 output is the bf16 norm's, cast.
    Reading the raw bf16 weight failed TPU_SHAPE_VARIANTS_STRICT_KEY's
    warmup (j-6974a567); it is the negative control here."""
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)
    from tests.utils.placeholder_signature import assert_same_placeholders
    from vllm_torchtpu.models.minimax_m3 import norm_hoist, quant

    hidden = 256
    norm = _norm(hidden, 7)
    root = nn.Module()
    root.a = norm
    norm_hoist.hoist(root)
    w = nn.Parameter(torch.randn(hidden, 32), requires_grad=False)

    def make_args(t):
        g = torch.Generator().manual_seed(t)
        return (
            torch.randn(t, hidden, generator=g).to(torch.bfloat16),
            torch.randn(t, hidden, generator=g).to(torch.bfloat16),
        )

    fixed = _cast_norm_forward(norm, w, 8, norm_hoist.gemma_weight)
    with torch.no_grad():
        assert_same_placeholders({"fixed": fixed}, make_args, num_tokens=(4, 8))
        old = _cast_norm_forward(norm, w, 8, lambda n: n.weight)
        with pytest.raises(AssertionError, match="placeholder lists differ"):
            assert_same_placeholders({"old": old}, make_args, num_tokens=(4, 8))

        # Same bits as before the fix (the old code computed w.float() + 1
        # inline), and the bf16 norm's values to within one e4m3 step.
        x, r = make_args(16)
        eps = norm.variance_epsilon
        out, out_r = quant.fused_add_rms_norm_e4m3(x, r, norm_hoist.gemma_weight(norm), eps)
        was, was_r = quant.fused_add_rms_norm_e4m3(x, r, norm.weight.float() + 1.0, eps)
        assert torch.equal(out.view(torch.uint8), was.view(torch.uint8))
        assert torch.equal(out_r.view(torch.int16), was_r.view(torch.int16))
        ref, ref_r = norm(x, r)
        assert torch.equal(ref_r.view(torch.int16), out_r.view(torch.int16))
        torch.testing.assert_close(out.float(), ref.float(), rtol=0.07, atol=1e-2)
