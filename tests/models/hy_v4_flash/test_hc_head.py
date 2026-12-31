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
"""`HCHead` runs in the iHC kernel: its checkpoint gates load into `HCPre`
shaped parameters, and the kernel then computes the unfused head and final
norm."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from tests.utils.interpret import v6e_off_tpu

HC, DIM, TOKENS = 4, 384, 40
EPS, HC_EPS = 1e-6, 1e-6


@pytest.fixture(autouse=True)
def _v6e_off_tpu():
    """Off a TPU, the kernel's `row_spec` asks `pltpu.get_tpu_info()` for a
    v6e's tiling."""
    with v6e_off_tpu():
        yield


def _loaded_head(gen):
    from vllm_torchtpu.models.hy_v4_flash.model import HCHead

    config = SimpleNamespace(hc_mult=HC, hidden_size=DIM, hc_eps=HC_EPS)
    head = HCHead(config)
    fn = torch.randn(HC, HC * DIM, generator=gen) * 0.02
    scale = torch.tensor([0.7])
    base = torch.randn(HC, generator=gen)
    for param, value in (
        (head.hc_head_fn, fn),
        (head.hc_head_scale, scale),
        (head.hc_head_base, base),
    ):
        param.weight_loader(param, value)
    return head, fn, scale, base


def test_hc_head_loads_into_pre_gate_rows():
    head, fn, scale, base = _loaded_head(torch.Generator().manual_seed(0))
    assert torch.equal(head.hc_head_fn[:HC], fn)
    assert torch.equal(head.hc_head_scale, torch.tensor([0.7, 0.0]))
    assert torch.equal(head.hc_head_base[:HC], base)
    assert not head.hc_head_fn[HC:].any() and not head.hc_head_base[HC:].any()


def _rms_norm(x, weight):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    return (x * weight.float()).bfloat16()


def test_hc_kernel_with_head_gates_matches_the_unfused_head():
    from vllm_torchtpu.models.hy_v4_flash.kernels import hc

    gen = torch.Generator().manual_seed(1)
    head, fn, scale, base = _loaded_head(gen)
    streams = torch.randn(TOKENS, HC, DIM, generator=gen).bfloat16()
    out = (torch.randn(TOKENS, DIM, generator=gen) * 3).bfloat16()
    post = torch.rand(TOKENS, HC, generator=gen) * 2
    out_weight = (torch.rand(DIM, generator=gen) + 0.5).bfloat16()
    weight = (torch.rand(DIM, generator=gen) + 0.5).bfloat16()

    def jnp_of(x):
        dtype = jnp.bfloat16 if x.dtype == torch.bfloat16 else jnp.float32
        return jnp.asarray(x.float().numpy(), dtype)

    _, got, _ = jax.jit(
        lambda *a: hc.hc_mix(
            *a[:7],
            jnp.zeros(4, jnp.int32),
            hc_rms_eps=EPS,
            hc_eps=HC_EPS,
            magnitude=2.0,
            norm_eps=EPS,
            out_norm_weight=a[7],
            out_norm_eps=EPS,
            block_tokens=8,
            interpret=jax.default_backend() != "tpu",
        )
    )(
        *map(
            jnp_of,
            (
                streams.flatten(1),
                out,
                post,
                head.hc_head_fn,
                # Stacks of one entry (`param_bank.stacked`).
                head.hc_head_scale[:, None],
                head.hc_head_base[:, None],
                weight[None],
                out_weight[None],
            ),
        )
    )

    # The torch path the kernel replaces: `HCLayer.add`, the old
    # `HCHead.forward` on the checkpoint's gates, then the final RMSNorm.
    normed = _rms_norm(out, out_weight).float()
    x = (post.unsqueeze(-1) * normed.unsqueeze(1) + streams.float()).bfloat16()
    flat = x.flatten(1).float()
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    pre = torch.sigmoid(flat @ fn.T * rstd * scale + base) + HC_EPS
    y = (pre.unsqueeze(-1) * x.float()).sum(1).bfloat16()
    want = _rms_norm(y, weight).float().numpy()

    got = np.asarray(got, np.float32)
    # One or two bf16 steps where a sum rounds the other way.
    np.testing.assert_allclose(got, want, rtol=2 / 128, atol=1e-2)
