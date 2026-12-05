# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/draft.py``: draft acceptance."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels.draft import (
    BLOCK,
    VERIFY,
    uniform_bits,
)


def reference_accept(first, targets, drafts, live, *, thresholds=None, seed=(0, 0)):
    """:func:`accept` in NumPy: ``(count, anchor, base, emitted)``."""
    targets = np.asarray(targets).reshape(-1, VERIFY)
    drafts = np.asarray(drafts).reshape(-1, BLOCK)
    requests = targets.shape[0]
    count = np.zeros(requests, np.int32)
    anchor = np.zeros(requests, np.int32)
    base = np.zeros(requests, np.int32)
    emitted = np.full((requests, VERIFY), -1, np.int32)
    for b in range(min(live, requests)):
        a = 0
        for j in range(BLOCK):
            if thresholds is None:
                ok = drafts[b, j] == targets[b, j]
            else:
                bits = int(uniform_bits(jnp.int32(seed[0]), jnp.int32(seed[1]), b, j))
                ok = bits < thresholds[j] and drafts[b, j] >= 0
            if not ok:
                break
            a += 1
        count[b], anchor[b], base[b] = a, targets[b, a], first[b] + a + 1
        emitted[b, :a] = drafts[b, :a]
        emitted[b, a] = targets[b, a]
    return count, anchor, base, emitted.reshape(-1)
