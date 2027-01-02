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
"""PyTorch CPU reference for two-pass flat-stream Gated DeltaNet (GDN) forking.

Kept outside ``vllm_torchtpu/layers/core/`` so edits to the CPU reference do
not invalidate compiled XLA caches hashed by ``tpu_compiler._RUNTIME_CACHE_KEY_PATHS``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _l2_normalize_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def _chunked_gdn_single_seq_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    init_state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 chunked gated delta rule using ``torch.linalg.solve_triangular``."""
    seq_len, num_heads, d_k = q.shape
    d_v = v.shape[-1]
    if seq_len == 0:
        return (
            torch.empty(0, num_heads, d_v, dtype=torch.float32, device=q.device),
            init_state,
        )

    scale = d_k**-0.5
    q = q * scale
    pad = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))

    num_chunks = (seq_len + pad) // chunk_size
    qc = q.view(num_chunks, chunk_size, num_heads, d_k).permute(0, 2, 1, 3)
    kc = k.view(num_chunks, chunk_size, num_heads, d_k).permute(0, 2, 1, 3)
    vc = v.view(num_chunks, chunk_size, num_heads, d_v).permute(0, 2, 1, 3)
    gc = g.view(num_chunks, chunk_size, num_heads).permute(0, 2, 1)
    bc = beta.view(num_chunks, chunk_size, num_heads).permute(0, 2, 1)

    g_cum = torch.cumsum(gc, dim=-1)
    idx = torch.arange(chunk_size, device=q.device)
    strict_lower = idx[:, None] > idx[None, :]
    lower_incl = idx[:, None] >= idx[None, :]

    g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    decay_strict = torch.where(
        strict_lower, torch.exp(g_diff), torch.zeros_like(g_diff)
    )
    decay_incl = torch.where(lower_incl, torch.exp(g_diff), torch.zeros_like(g_diff))

    k_beta = kc * bc.unsqueeze(-1)
    v_beta = vc * bc.unsqueeze(-1)

    kk = torch.matmul(k_beta, kc.transpose(-1, -2)) * decay_strict
    eye = torch.eye(chunk_size, device=q.device, dtype=torch.float32)
    tri_a = eye + kk

    rhs = torch.cat((v_beta, k_beta * torch.exp(g_cum).unsqueeze(-1)), dim=-1)
    sol = torch.linalg.solve_triangular(tri_a, rhs, upper=False, unitriangular=True)
    u_mat = sol[..., :d_v]
    w_mat = sol[..., d_v:]

    qk_attn = torch.matmul(qc, kc.transpose(-1, -2)) * decay_incl
    q_decay = qc * torch.exp(g_cum).unsqueeze(-1)

    state = init_state.clone()
    out_chunks: list[torch.Tensor] = []
    for c in range(num_chunks):
        v_new = u_mat[c] - torch.matmul(w_mat[c], state)
        o_inter = torch.matmul(q_decay[c], state)
        o_intra = torch.matmul(qk_attn[c], v_new)
        out_chunks.append((o_inter + o_intra).transpose(0, 1))

        valid_len = (
            chunk_size - pad if (c == num_chunks - 1 and pad > 0) else chunk_size
        )
        if valid_len == chunk_size:
            g_end = g_cum[c, :, -1]
            k_scaled = kc[c] * torch.exp(
                (g_end.unsqueeze(-1) - g_cum[c]).clamp(max=0.0)
            ).unsqueeze(-1)
            state = state * torch.exp(g_end).view(num_heads, 1, 1) + torch.matmul(
                k_scaled.transpose(-1, -2), v_new
            )
        else:
            g_end = g_cum[c, :, valid_len - 1]
            mask_v = (idx < valid_len).float().view(1, chunk_size, 1)
            k_scaled = (
                kc[c]
                * torch.exp((g_end.unsqueeze(-1) - g_cum[c]).clamp(max=0.0)).unsqueeze(
                    -1
                )
                * mask_v
            )
            state = state * torch.exp(g_end).view(num_heads, 1, 1) + torch.matmul(
                k_scaled.transpose(-1, -2), v_new * mask_v
            )

    out = torch.cat(out_chunks, dim=0)[:seq_len]
    return out, state


def _causal_conv1d_single_seq_torch(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    init_conv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len, conv_dim = x.shape
    kernel_size = conv_weight.shape[-1]
    if kernel_size < 2:
        raise ValueError(f"kernel_size must be >= 2, got {kernel_size}")
    if seq_len == 0:
        return torch.empty(0, conv_dim, dtype=x.dtype, device=x.device), init_conv
    x_full = torch.cat((init_conv.float(), x.float()), dim=0)
    w = conv_weight[:, 0, :].float()
    acc = torch.zeros(seq_len, conv_dim, dtype=torch.float32, device=x.device)
    for k in range(kernel_size):
        acc = acc + x_full[k : k + seq_len] * w[:, k].unsqueeze(0)
    if conv_bias is not None:
        acc = acc + conv_bias.float().unsqueeze(0)
    new_conv = x_full[-(kernel_size - 1) :].to(init_conv.dtype)
    return F.silu(acc), new_conv


def gdn_fork_ref(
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
    """CPU/PyTorch reference for two-pass flat-stream GDN forking.

    Args:
        qkv: ``[T, conv_dim]`` packed ``[prefixes][branches][pad]`` Q/K/V stream.
        b: ``[T, n_v]`` beta gate input.
        a: ``[T, n_v]`` decay gate input.
        conv_weight: ``[conv_dim, 1, K]`` depthwise conv1d weight (``K >= 2``).
        conv_bias: Optional ``[conv_dim]`` conv1d bias.
        a_log: ``[n_v]`` log-A parameter.
        dt_bias: ``[n_v]`` dt bias parameter.
        prefix_cu: ``[P_MAX + 1]`` int32 cumulative prefix offsets.
        n_prefixes: ``[1]`` int32 active prefix count.
        branch_cu: ``[B_MAX + 1]`` int32 cumulative branch offsets.
        branch_parent_idx: ``[B_MAX]`` int32 parent prefix index per branch.
        n_branches: ``[1]`` int32 active branch count.
        n_kq: Rank-local K/Q head count.
        n_v: Rank-local V head count.
        d_k: Key/query head dimension.
        d_v: Value head dimension.

    Returns:
        ``[T, n_v, d_v]`` tensor in ``qkv.dtype`` (zeros on padded tail slots).
    """
    seq_len, conv_dim = qkv.shape
    kernel_size = int(conv_weight.shape[-1])
    if kernel_size < 2:
        raise ValueError(f"kernel_size must be >= 2, got {kernel_size}")
    expected_conv_dim = 2 * n_kq * d_k + n_v * d_v
    if conv_dim != expected_conv_dim:
        raise ValueError(
            f"qkv.shape[1] ({conv_dim}) != 2*n_kq*d_k + n_v*d_v ({expected_conv_dim})"
        )
    if n_kq <= 0 or n_v <= 0 or n_v % n_kq != 0:
        raise ValueError(f"n_v ({n_v}) must be a positive multiple of n_kq ({n_kq})")
    p_max = int(prefix_cu.shape[0]) - 1
    b_max = int(branch_cu.shape[0]) - 1
    if p_max < 1 or b_max < 1:
        raise ValueError(
            f"p_max and b_max must be >= 1, got p_max={p_max}, b_max={b_max}"
        )
    if branch_parent_idx.shape != (b_max,):
        raise ValueError(
            f"branch_parent_idx must have shape {(b_max,)}, "
            f"got {tuple(branch_parent_idx.shape)}"
        )

    out = torch.zeros(seq_len, n_v, d_v, dtype=qkv.dtype, device=qkv.device)
    prefix_conv = torch.zeros(
        p_max, kernel_size - 1, conv_dim, dtype=torch.float32, device=qkv.device
    )
    prefix_rec = torch.zeros(
        p_max, n_v, d_k, d_v, dtype=torch.float32, device=qkv.device
    )

    key_dim = n_kq * d_k
    repeat_factor = n_v // n_kq
    n_pre = int(n_prefixes.reshape(-1)[0].item())
    n_br = int(n_branches.reshape(-1)[0].item())

    def _run_seq(
        start: int, end: int, c_init: torch.Tensor, r_init: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_c, c_new = _causal_conv1d_single_seq_torch(
            qkv[start:end], conv_weight, conv_bias, c_init
        )
        seg_len = end - start
        q_s = qkv_c[:, :key_dim].view(seg_len, n_kq, d_k)
        k_s = qkv_c[:, key_dim : 2 * key_dim].view(seg_len, n_kq, d_k)
        v_s = qkv_c[:, 2 * key_dim :].view(seg_len, n_v, d_v).float()
        if repeat_factor > 1:
            q_s = q_s.repeat_interleave(repeat_factor, dim=1)
            k_s = k_s.repeat_interleave(repeat_factor, dim=1)
        q_s = _l2_normalize_torch(q_s)
        k_s = _l2_normalize_torch(k_s)
        beta_s = torch.sigmoid(b[start:end].float())
        g_s = -torch.exp(a_log.float()).unsqueeze(0) * F.softplus(
            a[start:end].float() + dt_bias.float().unsqueeze(0)
        )
        o_s, r_new = _chunked_gdn_single_seq_torch(q_s, k_s, v_s, g_s, beta_s, r_init)
        return o_s.to(qkv.dtype), c_new, r_new

    for j in range(n_pre):
        s0, s1 = int(prefix_cu[j].item()), int(prefix_cu[j + 1].item())
        if s1 <= s0:
            continue
        o_s, c_new, r_new = _run_seq(s0, s1, prefix_conv[j], prefix_rec[j])
        out[s0:s1] = o_s
        prefix_conv[j] = c_new
        prefix_rec[j] = r_new

    for bi in range(n_br):
        s0, s1 = int(branch_cu[bi].item()), int(branch_cu[bi + 1].item())
        if s1 <= s0:
            continue
        p_idx = int(branch_parent_idx[bi].item())
        o_s, _, _ = _run_seq(s0, s1, prefix_conv[p_idx], prefix_rec[p_idx])
        out[s0:s1] = o_s

    return out
