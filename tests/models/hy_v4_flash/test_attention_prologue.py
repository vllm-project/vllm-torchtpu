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
"""TPU test of the attention layer's fused prologue op against its unfused
PyTorch math: the linears' `[out, in]` weights, the interleaved RoPE of
`rope_interleaved` and the `W_UK_T` absorption."""

import pytest
import torch

pytestmark = pytest.mark.tpu_test

HIDDEN, Q_LORA, LATENT, NOPE, ROPE, HEADS = 1024, 512, 512, 192, 64, 4
EPS = 1e-6


def _rms_norm(x, weight):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return (x * weight.float()).bfloat16()


def _proj(x, weight):
    return (x.float() @ weight.float().T).bfloat16()


def test_fused_prologue_op_matches_the_unfused_math():
    from vllm_torchtpu.models.hy_v4_flash.attention import rope_interleaved
    from vllm_torchtpu.models.hy_v4_flash.ops.attention import mla_prologue_op

    generator = torch.Generator().manual_seed(0)

    def randn(*shape, scale=1.0):
        return (torch.randn(shape, generator=generator) * scale).bfloat16()

    tokens = 48
    x = randn(tokens, HIDDEN)
    positions = torch.randint(0, 1 << 17, (tokens,), generator=generator).int()
    inv_freq = 1e4 ** (-torch.arange(0, ROPE, 2, dtype=torch.float32) / ROPE)
    q_norm = (torch.rand(Q_LORA, generator=generator) + 0.5).bfloat16()
    kv_norm = (torch.rand(LATENT, generator=generator) + 0.5).bfloat16()
    w_kv_a = randn(LATENT + ROPE, HIDDEN, scale=HIDDEN**-0.5)
    w_q_a = randn(Q_LORA, HIDDEN, scale=HIDDEN**-0.5)
    w_q_b = randn(HEADS * (NOPE + ROPE), Q_LORA, scale=Q_LORA**-0.5)
    w_uk_t = randn(HEADS, NOPE, LATENT, scale=NOPE**-0.5)
    # Stacks of one layer's entries (`param_bank.stacked`), and its indices.
    stacks = (inv_freq[:, None], q_norm[None], kv_norm[None])
    indices = torch.zeros(3, dtype=torch.int32)
    args = (x, positions, *stacks, w_kv_a, w_q_a, w_q_b, w_uk_t, indices)

    got = mla_prologue_op(EPS)(*(a.to("tpu") for a in args))

    q_c = _rms_norm(_proj(x, w_q_a), q_norm)
    kv = _proj(x, w_kv_a)
    q = _proj(q_c, w_q_b).view(tokens, HEADS, NOPE + ROPE)
    ql_nope = torch.einsum("thn,hnl->thl", q[..., :NOPE].float(), w_uk_t.float())
    want = (
        q_c,
        ql_nope.bfloat16(),
        rope_interleaved(q[..., NOPE:], positions, inv_freq).bfloat16(),
        _rms_norm(kv[:, :LATENT], kv_norm),
        rope_interleaved(kv[:, LATENT:], positions, inv_freq).bfloat16(),
    )
    # q_pe comes in the MLA kernel's 128 lanes, zeros past the RoPE dims.
    got = list(got)
    assert got[2].shape == (tokens, HEADS, 128), got[2].shape
    assert (got[2][..., ROPE:].cpu() == 0).all()
    got[2] = got[2][..., :ROPE]
    names = ("q_c", "ql_nope", "q_pe", "kv_c", "k_pe")
    for name, a, b in zip(names, got, want, strict=True):
        a, b = a.cpu().float(), b.float()
        assert a.shape == b.shape, (name, a.shape, b.shape)
        # Projections rounded the other way, carried through the norm or RoPE.
        tol = 2.0**-6 * b.abs().max().item()
        torch.testing.assert_close(a, b, rtol=0, atol=tol, msg=name)
