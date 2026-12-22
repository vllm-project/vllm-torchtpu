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
"""Float64 numpy reference for the FlashNucleus sampling semantics."""

from typing import NamedTuple

import numpy as np

GREEDY_TEMPERATURE = 1e-5
LANE_WIDTH = 128


class Reference(NamedTuple):
    """What one row of real-token logits must sample; every field is ``[vocab]``."""

    support: np.ndarray  # bool, tokens that can be sampled
    probs: np.ndarray  # float64, probability of sampling each token
    log_probs: np.ndarray  # float64, log softmax(logits / T), T = 1 if greedy
    ranks: np.ndarray  # int, count of logits >= this token's logit


def reference(
    logits: np.ndarray, temperature: float, top_k: int, top_p: float
) -> Reference:
    """Greedy, top-k then top-p sampling of one row, ties kept at both cutoffs."""
    z = np.asarray(logits, dtype=np.float64)
    is_greedy = temperature <= GREEDY_TEMPERATURE
    scaled = z - z.max() if is_greedy else (z - z.max()) / np.float64(temperature)
    weights = np.exp(scaled)
    if is_greedy:
        keep = np.arange(z.size) == np.argmax(z)
    else:
        keep = np.ones(z.size, dtype=bool)
        if 0 < top_k < z.size:
            keep = z >= np.sort(z)[-top_k]
        if top_p < 1.0:
            probs = np.where(keep, weights, 0.0) / weights[keep].sum()
            descending = np.sort(probs)[::-1]
            reaches_p = np.cumsum(descending) >= np.float64(top_p)
            keep &= probs >= descending[np.argmax(reaches_p)]
    return Reference(
        support=keep,
        probs=np.where(keep, weights, 0.0) / weights[keep].sum(),
        log_probs=scaled - np.log(weights.sum()),
        ranks=(z[None, :] >= z[:, None]).sum(axis=1),
    )


def dropped_bound(logits: np.ndarray, k_lane: int) -> float:
    """Largest logit that is not among the ``k_lane`` largest of its lane.

    Token ``j`` is in lane ``j % LANE_WIDTH``. Returns ``-inf`` when every lane
    holds at most ``k_lane`` tokens.
    """
    z = np.asarray(logits, dtype=np.float64)
    dropped = [np.sort(z[lane::LANE_WIDTH])[:-k_lane] for lane in range(LANE_WIDTH)]
    return max((lane.max() for lane in dropped if lane.size), default=-np.inf)


def certificate_mass(
    logits: np.ndarray, temperature: float, k_lane: int
) -> tuple[int, float]:
    """Count and probability mass of the tokens above ``dropped_bound``.

    A single pass that keeps ``k_lane`` tokens per lane has seen exactly these
    tokens for sure. It can sample top-k exactly when the count reaches
    ``top_k`` and top-p exactly when the mass reaches ``top_p``.
    """
    z = np.asarray(logits, dtype=np.float64)
    above = z > dropped_bound(z, k_lane)
    weights = np.exp((z - z.max()) / np.float64(temperature))
    return int(above.sum()), float(weights[above].sum() / weights.sum())
