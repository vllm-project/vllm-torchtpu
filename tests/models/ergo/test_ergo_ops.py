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
"""Ergo's PyTorch ops and its MXFP8 routed-experts kernel, on the host.

The kernel runs with gmm_v2's math in JAX in place of the Pallas kernel, which
needs a TPU.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from tests.models.ergo import ergo_test_utils as U
from vllm_torchtpu.models.ergo import ops
from vllm_torchtpu.models.ergo.kernels import routed_experts as jax_experts

BF16, FP32, FP8 = U.BF16, U.FP32, U.FP8
HIDDEN, INTER, EXPERTS, TOPK, EPS = 128, 64, 16, 4, 1e-12


def test_residual_coefficients_match_reference():
    """Both forms of upstream's coefficients, against float64."""
    scale = torch.linspace(-20.0, 20.0, 4001, dtype=FP32)
    branch, residual = ops.residual_coefficients(scale)
    s = scale.double()
    sigmoid = torch.sigmoid(s)
    assert torch.allclose(branch.double(), sigmoid, rtol=1e-6, atol=0)
    assert torch.allclose(
        residual.double(), torch.sqrt(1 - sigmoid**2), rtol=1e-5, atol=1e-30
    )
    # fp32 `1 - sigmoid²` cancels to 0 there; the large-scale form does not.
    naive = torch.sqrt(1.0 - branch * branch)
    assert (naive[scale > 17.5] == 0).all()
    assert (residual[scale > 17.5] > 0).all()


def test_residual_norm_matches_reference():
    """`ops.residual_norm` against float64 math with upstream's rounding points."""
    gen = torch.Generator().manual_seed(0)
    tokens, hidden, eps = 5, 64, 1e-12
    branch = torch.randn(tokens, hidden, generator=gen).to(BF16)
    shared = (torch.randn(tokens, hidden, generator=gen) * 30).to(BF16)
    residual = torch.randn(tokens, hidden, generator=gen) * 4
    post_w, next_w, shared_scale = (
        torch.rand(hidden, generator=gen) + 0.5 for _ in range(3)
    )
    coef_b, coef_r = ops.residual_coefficients(torch.randn(hidden, generator=gen))
    new_residual, next_input = ops.residual_norm(
        branch, residual, post_w, coef_b, coef_r, next_w, eps, shared, shared_scale
    )

    def norm(x):
        return x / torch.sqrt(x.square().mean(-1, keepdim=True) + eps)

    s = (norm(shared.double()) * shared_scale.double()).to(BF16).double()
    b = (branch.double() + s).to(BF16).double()
    expected = coef_b.double() * norm(b) * post_w.double() + coef_r.double() * (
        residual.double()
    )
    assert torch.allclose(new_residual.double(), expected, rtol=1e-5, atol=1e-5)
    assert next_input.dtype == BF16
    expected_next = (norm(expected) * next_w.double()).to(BF16)
    assert (next_input.float() - expected_next.float()).abs().max() <= 2**-6


def test_mxfp8_quant_dequant_jax_matches_torch():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, 256, generator=gen) * torch.logspace(-6, 6, 256)
    # Block maxima on exact powers of two times 448, and an all-zero block.
    x[0, :32] = 448.0 * 2.0**-3
    x[1, 32:64] = 0.0
    x = x.to(BF16)
    expected = ops.mxfp8_quant_dequant(x)
    got = jax_experts.mxfp8_quant_dequant(jnp.asarray(x.float().numpy(), jnp.bfloat16))
    assert torch.equal(torch.from_numpy(np.asarray(got, np.float32)), expected.float())
    # Every block is E4M3 values times one power of two at most 448 * scale.
    blocks = expected.float().unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(-1)
    assert (amax <= x.float().unflatten(-1, (-1, 32)).abs().amax(-1) * 1.0625).all()


def _reference_gmm(
    lhs, rhs, group_sizes, rhs_scale, preferred_element_type, **unused_kwargs
):
    """gmm_v2's math for block-scaled E4M3 rhs; rows past the groups are NaN
    (gmm_v2 leaves them unwritten with zero_initialize=False)."""
    ends = jnp.cumsum(group_sizes)
    rows = jnp.arange(lhs.shape[0])
    group = jnp.minimum(jnp.searchsorted(ends, rows, side="right"), rhs.shape[0] - 1)
    scale = jnp.repeat(rhs_scale[:, :, 0, :], ops.MXFP8_BLOCK, axis=1)
    weight = (rhs.astype(jnp.float32) * scale).astype(lhs.dtype)
    out = jnp.einsum(
        "mk,mkn->mn",
        lhs.astype(jnp.float32),
        weight[group].astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    out = jnp.where((rows < ends[-1])[:, None], out, jnp.nan)
    return out.astype(preferred_element_type)


def _to_jax(t: torch.Tensor) -> jax.Array:
    if t.dtype == BF16:
        return jnp.asarray(t.float().numpy(), jnp.bfloat16)
    if t.dtype == FP8:
        return jnp.asarray(t.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn)
    return jnp.asarray(t.numpy())


def _gmm_layout(experts: dict, start: int, count: int) -> list[torch.Tensor]:
    """Experts `[start, start + count)` as `ErgoExperts` lays them out for
    gmm_v2: K-major E4M3 weights, `[E, K / 32, 1, N]` FP32 scales."""
    layout = []
    for name in ("up_proj", "down_proj"):
        weight = experts[name][start : start + count]
        scale = torch.exp2(
            experts[f"{name}_scale"][start : start + count].float() - 127
        )
        layout += [
            weight.transpose(1, 2).contiguous(),
            scale.transpose(1, 2).unsqueeze(2).contiguous(),
        ]
    return [*layout, experts["expert_output_norm.scale"][start : start + count]]


def _case(tokens: int = 9):
    gen = torch.Generator().manual_seed(3)
    experts = U.random_experts(EXPERTS, HIDDEN, INTER)
    x = torch.randn(tokens, HIDDEN, generator=gen).to(BF16)
    ids = torch.rand(tokens, EXPERTS, generator=gen).topk(TOPK, dim=-1).indices
    weights = torch.rand(tokens, TOPK, generator=gen) + 0.1
    expected = U.reference_moe_routed(x, experts, ids, weights, EPS)
    return experts, x, ids.int(), weights, expected


@pytest.mark.parametrize(
    ("ep_size", "tokens", "row_block"),
    [(1, 9, 512), (4, 9, 512), (4, 64, 32)],
    ids=["tp1", "ep4", "ep4-row-blocks"],
)
def test_routed_experts_kernel_matches_reference(
    monkeypatch, ep_size, tokens, row_block
):
    """The JAX routed-experts kernel against the per-route reference; under
    EP the ranks' sums add up to it. With 64 tokens and 32-row blocks the
    requant and norm run block by block over each rank's computed rows."""
    monkeypatch.setattr(jax_experts, "gmm_v2", _reference_gmm)
    monkeypatch.setattr(jax_experts, "_ROW_BLOCK", row_block)
    experts, x, ids, weights, expected = _case(tokens)
    count = EXPERTS // ep_size
    total = torch.zeros(expected.shape, dtype=torch.float64)
    for rank in range(ep_size):
        layout = _gmm_layout(experts, rank * count, count)
        out = jax_experts.routed_experts(
            *(_to_jax(t) for t in (x, *layout, weights, ids)),
            jnp.int32(rank * count),
            topk=TOPK,
            eps=EPS,
            use_ep=ep_size > 1,
            use_sparse_core=False,
            onehot_moe_permute_threshold=0,
        )
        assert out.dtype == jnp.bfloat16
        total += torch.from_numpy(np.asarray(out, np.float32)).double()
    U.assert_bf16_close(total, expected)


@pytest.mark.parametrize("ep_size", [1, 4], ids=["tp1", "ep4"])
def test_routed_experts_torch_twin_matches_reference(ep_size):
    experts, x, ids, weights, expected = _case()
    count = EXPERTS // ep_size
    total = torch.zeros(expected.shape, dtype=torch.float64)
    for rank in range(ep_size):
        layout = _gmm_layout(experts, rank * count, count)
        start = None if ep_size == 1 else rank * count
        out = ops.routed_experts_reference(x, *layout, weights, ids, start, EPS)
        assert out.dtype == BF16
        total += out.double()
    U.assert_bf16_close(total, expected)
