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
"""TPU_MINIMAX_M3_MSA_INDEX_Q_LOCAL: the qk norm + rope kernel's extra index
heads equal their owner rank's index_q bit for bit, the base outputs are
unchanged, and the weight columns / head merge keep the split scoring's
all-gather order (interpret / CPU)."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as K

NQ, NKV, D, NE = 8, 1, 128, 3
KW = dict(num_heads=NQ, num_kv_heads=NKV, head_dim=D, eps=1e-6, q_head_major=True,
          interpret=True)


def _inputs(tokens, seed):
    rng = np.random.default_rng(seed)
    base = (NQ + 3 * NKV + 1) * D
    qkv = rng.standard_normal((tokens, base + NE * D), np.float32) * 3
    qkv = jnp.asarray(qkv, jnp.bfloat16)
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)).astype(np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (NQ + 2 * NKV + 1, D)).astype(np.float32))
    return qkv, cs, w, base


@pytest.mark.parametrize("tokens", [96, 128, 300])
def test_extra_heads_bit_equal_owner(tokens):
    qkv, cs, w, base = _inputs(tokens, tokens)
    ref = K.qk_norm_rope(qkv[:, :base], cs, w, **KW)
    got = K.qk_norm_rope(qkv, cs, w, extra_index_heads=NE, emit_extra=True, **KW)
    kept = K.qk_norm_rope(qkv, cs, w, extra_index_heads=NE, **KW)
    assert len(got) == 6 and len(kept) == 5
    for a, b, c in zip(got[:5], ref, kept):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(np.asarray(c), np.asarray(b))
    iq = (NQ + 2 * NKV) * D
    for h in range(NE):
        # The owner rank: the same columns in its index_q slot.
        cols = qkv[:, base + h * D : base + (h + 1) * D]
        owner = qkv[:, :base].at[:, iq : iq + D].set(cols)
        own = K.qk_norm_rope(owner, cs, w, **KW)[3]
        np.testing.assert_array_equal(
            np.asarray(got[5][:, h * D : (h + 1) * D]), np.asarray(own)
        )


def test_width_checked():
    qkv, cs, w, base = _inputs(16, 1)
    with pytest.raises(ValueError):
        K.qk_norm_rope(qkv, cs, w, **KW)
    with pytest.raises(ValueError):
        K.qk_norm_rope(qkv[:, :base], cs, w, emit_extra=True, **KW)


@pytest.mark.parametrize("rank", range(8))
def test_columns_and_merge_follow_gather_order(rank):
    from vllm_torchtpu.models.minimax_m3.attention import (
        extra_index_q_columns,
        merge_index_q_heads,
    )

    tp, replicas, k, t = 8, 2, 64, 5
    heads = tp // replicas
    head_cols = torch.randn(heads, k, D)
    head_scale = torch.rand(heads, D)
    gathered = torch.stack([head_cols[r // replicas] for r in range(tp)])
    gscale = torch.stack([head_scale[r // replicas] for r in range(tp)])
    own = rank // replicas
    cols, scales = extra_index_q_columns(gathered, gscale, own, replicas)
    assert cols.shape == (k, (heads - 1) * D) and scales.shape == ((heads - 1) * D,)
    # Local [K, N + extra] GEMM -> per-head outputs, merged = all-gather order.
    x = torch.randn(t, k)
    own_q = (x @ gathered[rank]).view(t, 1, D)
    extra_q = (x @ cols).view(t, heads - 1, D)
    merged = merge_index_q_heads(own_q, extra_q, own)
    allgather = torch.stack([x @ gathered[r] for r in range(tp)], dim=1)[:, ::replicas]
    torch.testing.assert_close(merged, allgather, rtol=0, atol=0)
    want_scale = torch.cat([head_scale[h] for h in range(heads) if h != own])
    torch.testing.assert_close(scales, want_scale, rtol=0, atol=0)


def test_window(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.attention import index_q_local_window

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", 65, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", 224, raising=False)
    assert [t for t in (48, 64, 96, 128, 224, 256) if index_q_local_window(t)] == [96, 128, 224]
