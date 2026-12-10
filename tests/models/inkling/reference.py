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
"""Float64 numpy oracles of Inkling's attention and short convolution, written
per request from transformers' ``modeling_inkling.py``.

Kept free of JAX, torch and vllm_torchtpu so the HF cross-check can import it
from a transformers-only environment.
"""

from __future__ import annotations

import numpy as np


def log_scaling_tau(positions: np.ndarray, n_floor: float, alpha: float) -> np.ndarray:
    """``1 + alpha * log(max((position + 1) / n_floor, 1))``."""
    return 1.0 + alpha * np.log(np.maximum((positions + 1) / n_floor, 1.0))


def attention(
    q: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    rel_states: np.ndarray,
    rel_proj: np.ndarray,
    q_positions: np.ndarray,
    *,
    scale: float,
    window: int | None,
    log_scaling: tuple[float, float] | None = None,
) -> np.ndarray:
    """One request: ``q [n, H, D]`` at ``q_positions`` over ``keys/values
    [L, KV, D]`` at positions ``0..L-1``; returns ``[n, H, D]``."""
    q, keys, values = (np.asarray(a, np.float64) for a in (q, keys, values))
    rel_states, rel_proj = (np.asarray(a, np.float64) for a in (rel_states, rel_proj))
    num_heads = q.shape[1]
    group = num_heads // keys.shape[1]
    rel_extent = rel_proj.shape[1]
    tau = np.ones(len(q_positions))
    if log_scaling is not None:
        tau = log_scaling_tau(np.asarray(q_positions, np.float64), *log_scaling)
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
            logits = tau[i] * ((k_h @ q[i, h]) * scale + bias)
            logits = logits[allowed]
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            out[i, h] = probs @ v_h[allowed]
    return out


def short_conv(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """One request's whole sequence ``x [L, C]`` with ``taps [K, C]`` by lag:
    ``y_t = x_t + sum_lag taps[lag] * x_{t - lag}``; returns ``[L, C]``."""
    x = np.asarray(x, np.float64)
    taps = np.asarray(taps, np.float64)
    y = x.copy()
    for t in range(x.shape[0]):
        for lag in range(min(taps.shape[0], t + 1)):
            y[t] += taps[lag] * x[t - lag]
    return y
