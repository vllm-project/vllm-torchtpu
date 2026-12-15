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
"""Float64 numpy oracles of Inkling2's attention, short convolution and block
attention residual, written per request from the model definition.

Kept free of JAX, torch and vllm_torchtpu so the HF cross-check can import it
from a transformers-only environment.
"""

from __future__ import annotations

import numpy as np


def attention(
    q: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    rel_states: np.ndarray,
    rel_proj: np.ndarray,
    sink: np.ndarray,
    q_positions: np.ndarray,
    *,
    scale: float,
    window: int | None,
) -> np.ndarray:
    """One request: ``q [n, H, D]`` at ``q_positions`` over ``keys/values
    [L, KV, D]`` at positions ``0..L-1``; returns ``[n, H, D]``."""
    q, keys, values = (np.asarray(a, np.float64) for a in (q, keys, values))
    rel_states, rel_proj, sink = (
        np.asarray(a, np.float64) for a in (rel_states, rel_proj, sink)
    )
    num_heads = q.shape[1]
    group = num_heads // keys.shape[1]
    rel_extent = rel_proj.shape[1]
    out = np.zeros(q.shape)
    for i, pos in enumerate(q_positions):
        for h in range(num_heads):
            k_h = keys[:, h // group]
            v_h = values[:, h // group]
            dist = pos - np.arange(keys.shape[0])
            allowed = dist >= 0
            if window is not None:
                allowed &= dist < window
            bias = np.zeros(keys.shape[0])
            in_extent = (dist >= 0) & (dist < rel_extent)
            bias[in_extent] = rel_states[i, h] @ rel_proj[:, dist[in_extent]]
            logits = (k_h @ q[i, h]) * scale + bias
            logits = np.append(logits[allowed], sink[i, h])
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            out[i, h] = probs[:-1] @ v_h[allowed]
    return out


def short_conv(
    x: np.ndarray, taps: np.ndarray, dyn_taps: np.ndarray | None = None
) -> np.ndarray:
    """One request's whole sequence ``x [L, C]`` with ``taps [K, C]`` by lag
    and optional per-token ``dyn_taps [L, H, K]``; returns ``[L, C]``."""
    x = np.asarray(x, np.float64)
    taps = np.asarray(taps, np.float64)
    length, channels = x.shape
    kernel_size = taps.shape[0]
    y = x.copy()
    for t in range(length):
        for lag in range(min(kernel_size, t + 1)):
            w = taps[lag].copy()
            if dyn_taps is not None:
                heads = dyn_taps.shape[1]
                w += np.repeat(
                    np.asarray(dyn_taps[t, :, lag], np.float64), channels // heads
                )
            y[t] += w * x[t - lag]
    sets = 1 if dyn_taps is None else 2
    return y / np.sqrt(sets * kernel_size + 1)


def block_attn_res(
    sources: list[np.ndarray], queries: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """``sources``: block states then the partial block, each ``[T, D]``;
    ``queries [nq, D]``; returns ``[nq, T, D]``."""
    stacked = np.stack([np.asarray(s, np.float64) for s in sources], axis=1)
    normed = stacked / np.sqrt((stacked**2).mean(-1, keepdims=True) + eps)
    queries = np.asarray(queries, np.float64).reshape(-1, stacked.shape[-1])
    logits = np.einsum("tnd,qd->qtn", normed, queries) / np.sqrt(stacked.shape[-1])
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    return np.einsum("qtn,tnd->qtd", probs, normed)
