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
"""CPU and TPU tests for two-pass state-forking Gated DeltaNet."""

from __future__ import annotations

import ast
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm_torchtpu.layers.adapter import gdn_fork_ref as gdn_fork_ref_mod
from vllm_torchtpu.layers.adapter.custom_ops import mamba_op_utils
from vllm_torchtpu.layers.adapter.custom_ops.gdn_fork_op import (
    gdn_fork_forward,
    get_fork_gdn_op,
)
from vllm_torchtpu.layers.core import gdn_fork as gdn_fork_mod
from vllm_torchtpu.layers.core.gdn_fork import jax_gdn_fork_two_pass_v3


def _independent_recurrent_gdn_single_seq(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    init_conv: torch.Tensor | None = None,
    init_rec: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32 token-by-token Conv1D + Gated Delta Rule reference.

    Does not call ``gdn_fork_ref`` or any private helper in ``gdn_fork.py``.
    """
    seq_len, conv_dim = qkv.shape
    kernel_size = int(conv_weight.shape[-1])
    c_state = (
        torch.zeros(kernel_size - 1, conv_dim, dtype=torch.float32)
        if init_conv is None
        else init_conv.float().clone()
    )
    r_state = (
        torch.zeros(n_v, d_k, d_v, dtype=torch.float32)
        if init_rec is None
        else init_rec.float().clone()
    )
    w = conv_weight[:, 0, :].float()
    bias = None if conv_bias is None else conv_bias.float()
    key_dim = n_kq * d_k
    repeat_factor = n_v // n_kq
    scale = d_k**-0.5
    exp_a = torch.exp(a_log.float())
    dt_b = dt_bias.float()

    outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        x_t = qkv[t].float()
        window = torch.cat((c_state, x_t.unsqueeze(0)), dim=0)  # [K, conv_dim]
        conv_t = (window * w.t()).sum(dim=0)
        if bias is not None:
            conv_t = conv_t + bias
        conv_t = F.silu(conv_t)
        c_state = window[1:]

        q_t = conv_t[:key_dim].view(n_kq, d_k)
        k_t = conv_t[key_dim : 2 * key_dim].view(n_kq, d_k)
        v_t = conv_t[2 * key_dim :].view(n_v, d_v)
        if repeat_factor > 1:
            q_t = q_t.repeat_interleave(repeat_factor, dim=0)
            k_t = k_t.repeat_interleave(repeat_factor, dim=0)
        q_t = q_t * torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + 1e-6) * scale
        k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=-1, keepdim=True) + 1e-6)

        beta_t = torch.sigmoid(b[t].float())  # [n_v]
        g_t = -exp_a * F.softplus(a[t].float() + dt_b)  # [n_v]

        r_state = r_state * torch.exp(g_t)[:, None, None]
        kv_mem = torch.einsum("hk,hkv->hv", k_t, r_state)
        delta = (v_t - kv_mem) * beta_t[:, None]
        r_state = r_state + torch.einsum("hk,hv->hkv", k_t, delta)
        o_t = torch.einsum("hk,hkv->hv", q_t, r_state)
        outputs.append(o_t)

    out = (
        torch.stack(outputs, dim=0)
        if outputs
        else torch.empty(0, n_v, d_v, dtype=torch.float32)
    )
    return out, c_state, r_state


def _unsafe_inplace_clobber_ref(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    prefix_cu: torch.Tensor,
    n_prefixes: torch.Tensor,
    branch_cu: torch.Tensor,
    branch_parent_idx: torch.Tensor,
    n_branches: torch.Tensor,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
) -> torch.Tensor:
    """Negative-control reference: branches mutate the shared parent slot in place."""
    seq_len, conv_dim = qkv.shape
    kernel_size = int(conv_weight.shape[-1])
    p_max = int(prefix_cu.shape[0]) - 1
    out = torch.zeros(seq_len, n_v, d_v, dtype=qkv.dtype)
    prefix_conv = torch.zeros(p_max, kernel_size - 1, conv_dim, dtype=torch.float32)
    prefix_rec = torch.zeros(p_max, n_v, d_k, d_v, dtype=torch.float32)

    for j in range(int(n_prefixes[0].item())):
        s0, s1 = int(prefix_cu[j].item()), int(prefix_cu[j + 1].item())
        o_s, c_new, r_new = _independent_recurrent_gdn_single_seq(
            qkv[s0:s1],
            b[s0:s1],
            a[s0:s1],
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            init_conv=prefix_conv[j],
            init_rec=prefix_rec[j],
        )
        out[s0:s1] = o_s.to(qkv.dtype)
        prefix_conv[j] = c_new
        prefix_rec[j] = r_new

    for bi in range(int(n_branches[0].item())):
        s0, s1 = int(branch_cu[bi].item()), int(branch_cu[bi + 1].item())
        p_idx = int(branch_parent_idx[bi].item())
        o_s, c_new, r_new = _independent_recurrent_gdn_single_seq(
            qkv[s0:s1],
            b[s0:s1],
            a[s0:s1],
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            init_conv=prefix_conv[p_idx],
            init_rec=prefix_rec[p_idx],
        )
        out[s0:s1] = o_s.to(qkv.dtype)
        # Deliberate bug: clobbers parent prefix slot for all subsequent siblings.
        prefix_conv[p_idx] = c_new
        prefix_rec[p_idx] = r_new

    return out


def _build_fork_metadata(
    prefix_lens_list: list[int],
    branches_per_prefix: list[list[int]],
    p_max: int,
    b_max: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    prefix_cu = np.zeros(p_max + 1, dtype=np.int32)
    branch_cu = np.zeros(b_max + 1, dtype=np.int32)
    branch_parent_idx = np.zeros(b_max, dtype=np.int32)

    prefix_spans: list[tuple[int, int]] = []
    branch_spans: list[tuple[int, int]] = []

    at = 0
    for j, p_len in enumerate(prefix_lens_list):
        prefix_cu[j] = at
        prefix_spans.append((at, at + p_len))
        at += p_len
    prefix_cu[len(prefix_lens_list) :] = at

    bi = 0
    for j, sfx_list in enumerate(branches_per_prefix):
        for m in sfx_list:
            branch_cu[bi] = at
            branch_parent_idx[bi] = j
            branch_spans.append((at, at + m))
            at += m
            bi += 1
    branch_cu[bi:] = at

    return (
        torch.from_numpy(prefix_cu),
        torch.tensor([len(prefix_lens_list)], dtype=torch.int32),
        torch.from_numpy(branch_cu),
        torch.from_numpy(branch_parent_idx),
        torch.tensor([bi], dtype=torch.int32),
        prefix_spans,
        branch_spans,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_two_pass_gdn_matches_independent_sequential_per_branch(
    dtype: torch.dtype, with_bias: bool
):
    torch.manual_seed(101)
    n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    p_max, b_max = 4, 8

    # Include a short prefix (< kernel_size - 1) and multi-chunk branch (> 64).
    prefix_lens_list = [2, 37]
    branches_per_prefix = [[70, 19], [23]]
    (
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        prefix_spans,
        branch_spans,
    ) = _build_fork_metadata(prefix_lens_list, branches_per_prefix, p_max, b_max)
    total_len = branch_spans[-1][1] + 13

    qkv = torch.randn((total_len, conv_dim), dtype=dtype)
    b = torch.randn((total_len, n_v), dtype=dtype) * 0.5
    a = torch.randn((total_len, n_v), dtype=dtype) * 0.5
    conv_weight = torch.randn((conv_dim, 1, kernel_size), dtype=dtype) * 0.5
    conv_bias = torch.randn((conv_dim,), dtype=dtype) * 0.25 if with_bias else None
    a_log = torch.randn((n_v,), dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn((n_v,), dtype=torch.float32) * 0.2

    out = gdn_fork_forward(
        qkv,
        b,
        a,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert out.dtype == dtype
    assert out.shape == (total_len, n_v, d_v)

    tol = 2e-5 if dtype == torch.float32 else 2e-2
    for bi, (bs, be) in enumerate(branch_spans):
        parent = int(branch_parent_idx[bi].item())
        ps, pe = prefix_spans[parent]
        qkv_cat = torch.cat((qkv[ps:pe], qkv[bs:be]), dim=0)
        b_cat = torch.cat((b[ps:pe], b[bs:be]), dim=0)
        a_cat = torch.cat((a[ps:pe], a[bs:be]), dim=0)
        seq_ref, _, _ = _independent_recurrent_gdn_single_seq(
            qkv_cat,
            b_cat,
            a_cat,
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
        p_len = pe - ps
        assert seq_ref[p_len:].abs().max().item() > 0.1
        assert (out[ps:pe].float() - seq_ref[:p_len]).abs().max().item() < tol
        assert (out[bs:be].float() - seq_ref[p_len:]).abs().max().item() < tol
    # Padded tail slots remain exactly zero.
    assert torch.equal(
        out[branch_spans[-1][1] :],
        torch.zeros_like(out[branch_spans[-1][1] :]),
    )


def test_two_pass_gdn_singleton_prefix_only_zero_branches():
    torch.manual_seed(77)
    n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    p_max, b_max = 4, 4

    (
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        prefix_spans,
        _,
    ) = _build_fork_metadata([29, 17], [[], []], p_max, b_max)
    assert int(n_branches[0].item()) == 0
    total_len = prefix_spans[-1][1] + 10

    qkv = torch.randn((total_len, conv_dim), dtype=torch.float32)
    b = torch.randn((total_len, n_v), dtype=torch.float32) * 0.5
    a = torch.randn((total_len, n_v), dtype=torch.float32) * 0.5
    conv_weight = torch.randn((conv_dim, 1, kernel_size), dtype=torch.float32) * 0.5
    a_log = torch.randn((n_v,), dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn((n_v,), dtype=torch.float32) * 0.2

    out = gdn_fork_forward(
        qkv,
        b,
        a,
        conv_weight,
        None,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    for ps, pe in prefix_spans:
        seq_ref, _, _ = _independent_recurrent_gdn_single_seq(
            qkv[ps:pe],
            b[ps:pe],
            a[ps:pe],
            conv_weight,
            None,
            a_log,
            dt_bias,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
        assert seq_ref.abs().max().item() > 0.1
        assert (out[ps:pe] - seq_ref).abs().max().item() < 2e-5


def test_negative_control_sibling_state_isolation_vs_unsafe_clobber():
    torch.manual_seed(9)
    n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    p_max, b_max = 4, 4

    (
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        _,
        branch_spans,
    ) = _build_fork_metadata([24], [[12, 12]], p_max, b_max)
    total_len = branch_spans[-1][1] + 8

    qkv = torch.randn((total_len, conv_dim), dtype=torch.float32)
    b = torch.randn((total_len, n_v), dtype=torch.float32) * 0.5
    a = torch.randn((total_len, n_v), dtype=torch.float32) * 0.5
    conv_weight = torch.randn((conv_dim, 1, kernel_size), dtype=torch.float32) * 0.5
    a_log = torch.randn((n_v,), dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn((n_v,), dtype=torch.float32) * 0.2

    base = gdn_fork_forward(
        qkv,
        b,
        a,
        conv_weight,
        None,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )

    qkv_mut = qkv.clone()
    b0_s, b0_e = branch_spans[0]
    b1_s, b1_e = branch_spans[1]
    qkv_mut[b0_s:b0_e] += 25.0

    mut_safe = gdn_fork_forward(
        qkv_mut,
        b,
        a,
        conv_weight,
        None,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert torch.equal(mut_safe[b1_s:b1_e], base[b1_s:b1_e])
    assert (mut_safe[b0_s:b0_e] - base[b0_s:b0_e]).abs().max().item() > 0.1

    mut_clobber = _unsafe_inplace_clobber_ref(
        qkv_mut,
        b,
        a,
        conv_weight,
        None,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert (mut_clobber[b1_s:b1_e] - base[b1_s:b1_e]).abs().max().item() > 1e-2


def test_gdn_fork_entry_assertions_and_op_cache(monkeypatch):
    n_kq, n_v, d_k, d_v, k = 1, 2, 128, 128, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    qkv = jnp.zeros((16, conv_dim), dtype=jnp.bfloat16)
    b = jnp.zeros((16, n_v), dtype=jnp.bfloat16)
    a = jnp.zeros((16, n_v), dtype=jnp.bfloat16)
    cw = jnp.zeros((conv_dim, 1, k), dtype=jnp.bfloat16)
    a_log = jnp.zeros((n_v,), dtype=jnp.float32)
    dt_bias = jnp.zeros((n_v,), dtype=jnp.float32)
    p_cu = jnp.array([0, 8], dtype=jnp.int32)
    b_cu = jnp.array([8, 16], dtype=jnp.int32)
    parent = jnp.array([0], dtype=jnp.int32)
    n_one = jnp.array([1], dtype=jnp.int32)

    with pytest.raises(ValueError, match="2D"):
        jax_gdn_fork_two_pass_v3(
            jnp.zeros((16,), dtype=jnp.bfloat16),
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="2\\*n_kq\\*d_k"):
        jax_gdn_fork_two_pass_v3(
            jnp.zeros((16, conv_dim + 4), dtype=jnp.bfloat16),
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="positive multiple of n_kq"):
        jax_gdn_fork_two_pass_v3(
            jnp.zeros((16, 2 * 2 * d_k + 3 * d_v), dtype=jnp.bfloat16),
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=2,
            n_v=3,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="kernel_size must be >= 2"):
        jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=1,
        )
    with pytest.raises(ValueError, match="multiples of TPU num_lanes"):
        jax_gdn_fork_two_pass_v3(
            jnp.zeros((16, 2 * 1 * 64 + 2 * 64), dtype=jnp.bfloat16),
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=1,
            n_v=2,
            d_k=64,
            d_v=64,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="p_max and b_max must be >= 1"):
        jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            cw,
            a_log,
            dt_bias,
            jnp.zeros((1,), dtype=jnp.int32),
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="p_max and b_max must be >= 1"):
        jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="branch_parent_idx must have shape"):
        jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            n_one,
            b_cu,
            jnp.zeros((2,), dtype=jnp.int32),
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )
    with pytest.raises(ValueError, match="shape \\(1,\\)"):
        jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu,
            jnp.array(1, dtype=jnp.int32),
            b_cu,
            parent,
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )

    # Verify prefix_cu/branch_cu ndim == 1 check.
    with pytest.raises(ValueError, match="1D"):
        jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            cw,
            a_log,
            dt_bias,
            p_cu[None, :],
            n_one,
            b_cu,
            parent,
            n_one,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=k,
        )

    # Verify gdn_fork_ref admission checks via CPU gdn_fork_forward.
    qkv_cpu = torch.zeros((16, conv_dim), dtype=torch.float32)
    b_cpu = torch.zeros((16, n_v), dtype=torch.float32)
    a_cpu = torch.zeros((16, n_v), dtype=torch.float32)
    cw_cpu = torch.zeros((conv_dim, 1, k), dtype=torch.float32)
    al_cpu = torch.zeros((n_v,), dtype=torch.float32)
    db_cpu = torch.zeros((n_v,), dtype=torch.float32)
    pcu_cpu = torch.tensor([0, 8], dtype=torch.int32)
    bcu_cpu = torch.tensor([8, 12], dtype=torch.int32)
    par_cpu = torch.tensor([0], dtype=torch.int32)
    one_cpu = torch.tensor([1], dtype=torch.int32)

    with pytest.raises(ValueError, match="p_max and b_max must be >= 1"):
        gdn_fork_forward(
            qkv_cpu,
            b_cpu,
            a_cpu,
            cw_cpu,
            None,
            al_cpu,
            db_cpu,
            torch.tensor([0], dtype=torch.int32),
            one_cpu,
            bcu_cpu,
            par_cpu,
            one_cpu,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
    with pytest.raises(ValueError, match="2\\*n_kq\\*d_k"):
        gdn_fork_forward(
            torch.zeros((16, conv_dim - 1), dtype=torch.float32),
            b_cpu,
            a_cpu,
            cw_cpu,
            None,
            al_cpu,
            db_cpu,
            pcu_cpu,
            one_cpu,
            bcu_cpu,
            par_cpu,
            one_cpu,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
    with pytest.raises(ValueError, match="positive multiple of n_kq"):
        gdn_fork_forward(
            torch.zeros((16, 2 * 3 * d_k + 4 * d_v), dtype=torch.float32),
            b_cpu,
            a_cpu,
            torch.zeros((2 * 3 * d_k + 4 * d_v, 1, k), dtype=torch.float32),
            None,
            al_cpu,
            db_cpu,
            pcu_cpu,
            one_cpu,
            bcu_cpu,
            par_cpu,
            one_cpu,
            n_kq=3,
            n_v=4,
            d_k=d_k,
            d_v=d_v,
        )
    with pytest.raises(ValueError, match="kernel_size"):
        gdn_fork_forward(
            qkv_cpu,
            b_cpu,
            a_cpu,
            torch.zeros((conv_dim, 1, 1), dtype=torch.float32),
            None,
            al_cpu,
            db_cpu,
            pcu_cpu,
            one_cpu,
            bcu_cpu,
            par_cpu,
            one_cpu,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
    with pytest.raises(ValueError, match="branch_parent_idx"):
        gdn_fork_forward(
            qkv_cpu,
            b_cpu,
            a_cpu,
            cw_cpu,
            None,
            al_cpu,
            db_cpu,
            pcu_cpu,
            one_cpu,
            bcu_cpu,
            torch.zeros((2,), dtype=torch.int32),
            one_cpu,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )

    # Empty branch segment (m == 0, s1 <= s0) is skipped cleanly on CPU ref.
    empty_bcu = torch.tensor([8, 8], dtype=torch.int32)
    out_empty_br = gdn_fork_forward(
        qkv_cpu,
        b_cpu,
        a_cpu,
        cw_cpu,
        None,
        al_cpu,
        db_cpu,
        pcu_cpu,
        one_cpu,
        empty_bcu,
        par_cpu,
        one_cpu,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert torch.equal(out_empty_br[8:], torch.zeros_like(out_empty_br[8:]))

    # Unsupported non-TPU/non-CPU device raises explicitly.
    with pytest.raises(ValueError, match="supports only 'tpu' and 'cpu'"):
        gdn_fork_forward(
            torch.empty((16, conv_dim), device="meta"),
            torch.empty((16, n_v), device="meta"),
            torch.empty((16, n_v), device="meta"),
            torch.empty((conv_dim, 1, k), device="meta"),
            None,
            torch.empty((n_v,), device="meta"),
            torch.empty((n_v,), device="meta"),
            torch.empty((2,), dtype=torch.int32, device="meta"),
            torch.empty((1,), dtype=torch.int32, device="meta"),
            torch.empty((2,), dtype=torch.int32, device="meta"),
            torch.empty((1,), dtype=torch.int32, device="meta"),
            torch.empty((1,), dtype=torch.int32, device="meta"),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )

    # Verify get_fork_gdn_op registers ONE shared op (with optional conv_bias)
    # through get_shared_mamba_jax_op, passes donate_argnums=(), returns the
    # bare tensor directly (not result[0]), validates arity, and registers a
    # Tensor-returning fake impl.
    created: list[str] = []
    donate_seen: list[object] = []
    registered_fakes: list[object] = []
    sentinel = torch.empty((16, 4, 128), dtype=torch.bfloat16)
    seen_calls: list[int] = []

    class _FakeOp:
        def register_fake(self, fn):
            registered_fakes.append(fn)

        def __call__(self, *args):
            seen_calls.append(len(args))
            return sentinel

    def _fake_jax_op(name, fn, **kwargs):
        created.append(name)
        donate_seen.append(kwargs.get("donate_argnums"))
        return _FakeOp()

    monkeypatch.setattr(mamba_op_utils, "_shared_mamba_ops", {})
    monkeypatch.setattr(mamba_op_utils.pallas, "jax_op", _fake_jax_op)
    op_a = get_fork_gdn_op(2, 4, 128, 128, 4)
    op_b = get_fork_gdn_op(2, 4, 128, 128, 4)
    op_c = get_fork_gdn_op(2, 4, 128, 128, 3)
    assert op_a is not None and op_b is not None and op_c is not None
    assert len(created) == 2
    assert donate_seen == [(), ()]
    assert len(registered_fakes) == 2
    dummy_args = tuple(torch.zeros((1,)) for _ in range(11))
    assert op_a(*dummy_args) is sentinel
    assert op_a(*dummy_args, None) is sentinel
    assert op_a(*dummy_args, torch.zeros((1,))) is sentinel
    assert seen_calls == [11, 12, 12]
    with pytest.raises(TypeError, match="expected 11..12 positional operands"):
        op_a(*dummy_args[:10])
    with pytest.raises(TypeError, match="expected 11..12 positional operands"):
        op_a(*dummy_args, None, None)
    for dt in (torch.bfloat16, torch.float32):
        for fake_fn in registered_fakes:
            fake_out = fake_fn(torch.empty((32, 1024), dtype=dt))
            assert isinstance(fake_out, torch.Tensor)
            assert fake_out.shape == (32, 4, 128) and fake_out.dtype == dt


def test_gdn_fork_core_is_torch_free_and_ref_excluded_from_compile_cache_key():
    assert gdn_fork_mod.__file__ is not None
    tree = ast.parse(Path(gdn_fork_mod.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "torch_tpu" not in imported

    from vllm_torchtpu.compilation import tpu_compiler

    assert gdn_fork_ref_mod.__file__ is not None
    ref_path = Path(gdn_fork_ref_mod.__file__).resolve()
    hashed = {
        p.resolve()
        for p in tpu_compiler._iter_runtime_cache_key_files(tpu_compiler._source_root())
    }
    assert Path(gdn_fork_mod.__file__).resolve() in hashed
    assert ref_path not in hashed


@pytest.mark.parametrize("with_bias", [False, True])
def test_jax_gdn_fork_two_pass_v3_cpu_via_gdn_attention_ref(
    monkeypatch, with_bias: bool
):
    """Exercise jax_gdn_fork_two_pass_v3 slot indexing, ckpt_indices/read_offsets,
    br_seq_lens, and merge on CPU CI by patching fused_conv1d_gdn over
    gdn_attention_ref.
    """
    from tests.kernels.test_gdn_attention_v3 import gdn_attention_ref

    torch.manual_seed(43)
    n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 128, 128, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    p_max, b_max = 4, 8

    prefix_lens_list = [2, 37]
    branches_per_prefix = [[41, 19], [23]]
    (
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        prefix_spans,
        branch_spans,
    ) = _build_fork_metadata(prefix_lens_list, branches_per_prefix, p_max, b_max)
    branch_end = branch_spans[-1][1]
    total_len = branch_end + 11

    qkv = torch.randn((total_len, conv_dim), dtype=torch.float32) * 0.5
    b = torch.randn((total_len, n_v), dtype=torch.float32) * 0.3
    a = torch.randn((total_len, n_v), dtype=torch.float32) * 0.3
    conv_weight = torch.randn((conv_dim, 1, kernel_size), dtype=torch.float32) * 0.3
    conv_bias = (
        torch.randn((conv_dim,), dtype=torch.float32) * 0.2 if with_bias else None
    )
    a_log = torch.randn((n_v,), dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn((n_v,), dtype=torch.float32) * 0.2

    observed_calls: list[dict[str, object]] = []

    def _ref_fused_conv1d_gdn(
        *,
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        n_kq,
        n_v,
        d_k,
        d_v,
        kernel_size,
        num_spec_tokens=0,
        read_offsets=None,
        ckpt_indices=None,
        prefill_only=False,
        zero_initialize_out=False,
    ):
        assert prefill_only is True
        assert zero_initialize_out is True
        observed_calls.append(
            {
                "state_slots": int(states[0].shape[0]),
                "num_spec_tokens": num_spec_tokens,
                "has_ckpt_indices": ckpt_indices is not None,
            }
        )
        if ckpt_indices is None:
            return gdn_attention_ref(
                qkv=qkv,
                b=b,
                a=a,
                states=states,
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                distribution=distribution,
                seq_lens=seq_lens,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
            )

        assert num_spec_tokens == 1
        assert read_offsets is not None
        assert ckpt_indices.shape == (int(state_indices.shape[0]), 2)
        conv_state, rec_state = states
        new_conv = jnp.array(conv_state)
        new_rec = jnp.array(rec_state)
        out = jnp.zeros((qkv.shape[0], n_v * d_v), dtype=qkv.dtype)
        n_valid = int(distribution[2])
        for s in range(n_valid):
            r_slot = int(ckpt_indices[s, int(read_offsets[s])])
            w_slot = int(ckpt_indices[s, 0])
            s0 = int(query_start_loc[s])
            s1 = int(query_start_loc[s + 1])
            if s1 <= s0:
                continue
            # Read from the mutable in-place buffers (new_conv/new_rec) to
            # mirror real fused_conv1d_gdn state donation and catch any
            # regression that clobbers a shared parent slot.
            (c_out, r_out), o_one = gdn_attention_ref(
                qkv=qkv,
                b=b,
                a=a,
                states=(
                    new_conv[r_slot : r_slot + 1],
                    new_rec[r_slot : r_slot + 1],
                ),
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=jnp.array([s0, s1], dtype=jnp.int32),
                state_indices=jnp.array([0], dtype=jnp.int32),
                distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
                seq_lens=jnp.array([int(seq_lens[s])], dtype=jnp.int32),
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
            )
            out = out.at[s0:s1].set(o_one[s0:s1])
            new_conv = new_conv.at[w_slot].set(c_out[0])
            new_rec = new_rec.at[w_slot].set(r_out[0])
        return (new_conv, new_rec), out

    monkeypatch.setattr(
        gdn_fork_mod.gdn_v3_wrapper, "fused_conv1d_gdn", _ref_fused_conv1d_gdn
    )

    jax_out = np.asarray(
        jax_gdn_fork_two_pass_v3(
            jnp.asarray(qkv.numpy()),
            jnp.asarray(b.numpy()),
            jnp.asarray(a.numpy()),
            jnp.asarray(conv_weight.numpy()),
            jnp.asarray(a_log.numpy()),
            jnp.asarray(dt_bias.numpy()),
            jnp.asarray(prefix_cu.numpy()),
            jnp.asarray(n_prefixes.numpy()),
            jnp.asarray(branch_cu.numpy()),
            jnp.asarray(branch_parent_idx.numpy()),
            jnp.asarray(n_branches.numpy()),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_bias=None if conv_bias is None else jnp.asarray(conv_bias.numpy()),
        )
    )

    # Zero b_max state copy: both passes operate on P_MAX + 1 slots only.
    assert observed_calls == [
        {"state_slots": p_max + 1, "num_spec_tokens": 0, "has_ckpt_indices": False},
        {"state_slots": p_max + 1, "num_spec_tokens": 1, "has_ckpt_indices": True},
    ]
    np.testing.assert_array_equal(
        jax_out[branch_end:], np.zeros_like(jax_out[branch_end:])
    )
    for bi, (bs, be) in enumerate(branch_spans):
        parent = int(branch_parent_idx[bi].item())
        ps, pe = prefix_spans[parent]
        seq_ref, _, _ = _independent_recurrent_gdn_single_seq(
            torch.cat((qkv[ps:pe], qkv[bs:be]), dim=0),
            torch.cat((b[ps:pe], b[bs:be]), dim=0),
            torch.cat((a[ps:pe], a[bs:be]), dim=0),
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
        p_len = pe - ps
        assert np.max(np.abs(jax_out[ps:pe] - seq_ref[:p_len].numpy())) < 1e-4
        assert np.max(np.abs(jax_out[bs:be] - seq_ref[p_len:].numpy())) < 1e-4

    # Verify gdn_fork_ref ignores inactive tail slots in branch_parent_idx
    # without eagerly indexing b_max slots.
    sentinel_parent = branch_parent_idx.clone()
    sentinel_parent[int(n_branches.item()) :] = 999
    ref_out = gdn_fork_ref_mod.gdn_fork_ref(
        qkv,
        b,
        a,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        sentinel_parent,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert np.max(np.abs(ref_out.numpy() - jax_out)) < 1e-4

    # Also verify n_branches == 0 path through jax_gdn_fork_two_pass_v3.
    pcu0, npre0, bcu0, bpar0, nbr0, psp0, _ = _build_fork_metadata(
        [29], [[]], p_max, b_max
    )
    p0, p1 = psp0[0]
    t0 = p1 + 7
    out0 = np.asarray(
        jax_gdn_fork_two_pass_v3(
            jnp.asarray(qkv[:t0].numpy()),
            jnp.asarray(b[:t0].numpy()),
            jnp.asarray(a[:t0].numpy()),
            jnp.asarray(conv_weight.numpy()),
            jnp.asarray(a_log.numpy()),
            jnp.asarray(dt_bias.numpy()),
            jnp.asarray(pcu0.numpy()),
            jnp.asarray(npre0.numpy()),
            jnp.asarray(bcu0.numpy()),
            jnp.asarray(bpar0.numpy()),
            jnp.asarray(nbr0.numpy()),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_bias=None if conv_bias is None else jnp.asarray(conv_bias.numpy()),
        )
    )
    ref0, _, _ = _independent_recurrent_gdn_single_seq(
        qkv[p0:p1],
        b[p0:p1],
        a[p0:p1],
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert np.max(np.abs(out0[p0:p1] - ref0.numpy())) < 1e-4
    np.testing.assert_array_equal(out0[p1:t0], np.zeros_like(out0[p1:t0]))


@pytest.mark.tpu_test
@pytest.mark.parametrize("with_bias", [False, True])
def test_gdn_fork_v3_tpu_parity_and_isolation(with_bias: bool):
    import torch_tpu  # noqa: F401

    torch.manual_seed(31)
    n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 128, 128, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    p_max, b_max = 4, 8

    # Boundary coverage: short prefix (2 < kernel_size - 1) for partial conv
    # state handoff, multi-chunk branch (160 > 128) for inter-tile carry, and
    # non-aligned lengths with total_len % 4 != 0.
    prefix_lens_list = [2, 95]
    branches_per_prefix = [[160, 35], [51]]
    (
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        prefix_spans,
        branch_spans,
    ) = _build_fork_metadata(prefix_lens_list, branches_per_prefix, p_max, b_max)
    branch_end = branch_spans[-1][1]
    total_len = branch_end + 19  # 362 (% 4 == 2)

    # Scale inputs so GDN outputs have O(0.2..0.6) magnitude after L2-norm +
    # d_k**-0.5 scaling, ensuring an all-zero kernel output cannot pass.
    qkv = torch.randn((total_len, conv_dim), dtype=torch.bfloat16) * 2.0
    b = torch.randn((total_len, n_v), dtype=torch.bfloat16) * 0.5
    a = torch.randn((total_len, n_v), dtype=torch.bfloat16) * 0.5
    conv_weight = torch.randn((conv_dim, 1, kernel_size), dtype=torch.bfloat16) * 0.5
    conv_bias = (
        torch.randn((conv_dim,), dtype=torch.bfloat16) * 0.25 if with_bias else None
    )
    a_log = torch.randn((n_v,), dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn((n_v,), dtype=torch.float32) * 0.2

    # Exercise tpu_op=None lazy lookup on the first call, prebound op on second.
    tpu_out_lazy = gdn_fork_forward(
        qkv.to("tpu"),
        b.to("tpu"),
        a.to("tpu"),
        conv_weight.to("tpu"),
        None if conv_bias is None else conv_bias.to("tpu"),
        a_log.to("tpu"),
        dt_bias.to("tpu"),
        prefix_cu.to("tpu"),
        n_prefixes.to("tpu"),
        branch_cu.to("tpu"),
        branch_parent_idx.to("tpu"),
        n_branches.to("tpu"),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        tpu_op=None,
    ).cpu()
    op = get_fork_gdn_op(n_kq, n_v, d_k, d_v, kernel_size)
    tpu_out = gdn_fork_forward(
        qkv.to("tpu"),
        b.to("tpu"),
        a.to("tpu"),
        conv_weight.to("tpu"),
        None if conv_bias is None else conv_bias.to("tpu"),
        a_log.to("tpu"),
        dt_bias.to("tpu"),
        prefix_cu.to("tpu"),
        n_prefixes.to("tpu"),
        branch_cu.to("tpu"),
        branch_parent_idx.to("tpu"),
        n_branches.to("tpu"),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        tpu_op=op,
    ).cpu()
    assert torch.equal(tpu_out_lazy, tpu_out)
    assert torch.isfinite(tpu_out).all()
    assert torch.equal(tpu_out[branch_end:], torch.zeros_like(tpu_out[branch_end:]))

    # Compare every prefix and branch against the independent FP32 recurrent ref.
    for bi, (bs, be) in enumerate(branch_spans):
        parent = int(branch_parent_idx[bi].item())
        ps, pe = prefix_spans[parent]
        seq_ref, _, _ = _independent_recurrent_gdn_single_seq(
            torch.cat((qkv[ps:pe], qkv[bs:be]), dim=0),
            torch.cat((b[ps:pe], b[bs:be]), dim=0),
            torch.cat((a[ps:pe], a[bs:be]), dim=0),
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        )
        p_len = pe - ps
        assert seq_ref[p_len:].abs().max().item() > 0.1
        p_rel = (
            (tpu_out[ps:pe].float() - seq_ref[:p_len]).norm() / seq_ref[:p_len].norm()
        ).item()
        b_rel = (
            (tpu_out[bs:be].float() - seq_ref[p_len:]).norm() / seq_ref[p_len:].norm()
        ).item()
        # BF16 conv + chunked GDN relative error margin vs FP32 token-by-token ref.
        assert p_rel < 3e-2, f"prefix {parent} rel_err={p_rel}"
        assert b_rel < 3e-2, f"branch {bi} rel_err={b_rel}"

    # Sibling isolation + must-fail control on real TPU gdn/v3 kernel.
    qkv_mut = qkv.clone()
    b0_s, b0_e = branch_spans[0]
    b1_s, b1_e = branch_spans[1]
    qkv_mut[b0_s:b0_e] = 8.0
    tpu_mut = gdn_fork_forward(
        qkv_mut.to("tpu"),
        b.to("tpu"),
        a.to("tpu"),
        conv_weight.to("tpu"),
        None if conv_bias is None else conv_bias.to("tpu"),
        a_log.to("tpu"),
        dt_bias.to("tpu"),
        prefix_cu.to("tpu"),
        n_prefixes.to("tpu"),
        branch_cu.to("tpu"),
        branch_parent_idx.to("tpu"),
        n_branches.to("tpu"),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        tpu_op=op,
    ).cpu()
    for ps, pe in prefix_spans:
        assert torch.equal(tpu_mut[ps:pe], tpu_out[ps:pe])
    assert torch.equal(tpu_mut[b1_s:b1_e], tpu_out[b1_s:b1_e])
    assert (
        tpu_mut[b0_s:b0_e].float() - tpu_out[b0_s:b0_e].float()
    ).abs().max().item() > 0.2

    # Singleton prefix-only (n_branches == 0) path + fullgraph torch.compile trace.
    pcu0, npre0, bcu0, bpar0, nbr0, psp0, _ = _build_fork_metadata(
        [77], [[]], p_max, b_max
    )
    p0, p1 = psp0[0]
    t0 = p1 + 19

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _compiled_gdn(qkv_t, b_t, a_t, cw_t, cb_t, al_t, db_t, pc, np_, bc, bp, nb):
        return gdn_fork_forward(
            qkv_t,
            b_t,
            a_t,
            cw_t,
            cb_t,
            al_t,
            db_t,
            pc,
            np_,
            bc,
            bp,
            nb,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            tpu_op=op,
        )

    out0 = _compiled_gdn(
        qkv[:t0].to("tpu"),
        b[:t0].to("tpu"),
        a[:t0].to("tpu"),
        conv_weight.to("tpu"),
        None if conv_bias is None else conv_bias.to("tpu"),
        a_log.to("tpu"),
        dt_bias.to("tpu"),
        pcu0.to("tpu"),
        npre0.to("tpu"),
        bcu0.to("tpu"),
        bpar0.to("tpu"),
        nbr0.to("tpu"),
    ).cpu()
    ref0, _, _ = _independent_recurrent_gdn_single_seq(
        qkv[p0:p1],
        b[p0:p1],
        a[p0:p1],
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    assert torch.isfinite(out0).all()
    assert torch.equal(out0[p1:t0], torch.zeros_like(out0[p1:t0]))
    assert ref0.abs().max().item() > 0.2
    assert ((out0[p0:p1].float() - ref0).norm() / ref0.norm()).item() < 3e-2
