# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark context rows into the commit's draft_swa layout (CPU)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_dspark as pds

pytestmark = pytest.mark.cpu_test


def test_ring_rows_put_each_draft_row_at_its_piece_and_position():
    chunks = [
        pp.PromptChunk(0, 1000, 1999, 2000, 2000),  # final: decoder 1872..1998
        pp.PromptChunk(1, 0, 60, 61, 61),  # short final
        pp.PromptChunk(2, 5000, 5500, 8000, 8000),  # middle: no decoder rows
        pp.PromptChunk(3, 900, 1450, 1000, 1500, replay_start=900),  # resumed
    ]
    (window,) = pp.step_windows(chunks)
    slots = window.decoder_slots()
    positions = window.decoder_positions()
    desc = window.descriptor()
    draft_first = desc[pp.FIELD["draft_first"]]
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((3, window.decoder_size, 512)).astype(np.float32)
    out = np.asarray(
        pds.ring_rows(
            jnp.asarray(rows),
            jnp.asarray(slots),
            jnp.asarray(positions),
            jnp.asarray(draft_first),
        )
    )
    expected = np.zeros((3, 16, 128, 512), np.float32)
    written = 0
    for t, (k, p) in enumerate(zip(slots, positions)):
        if k >= 0 and p >= draft_first[k]:
            expected[:, k, p % 128] = rows[:, t]
            written += 1
    np.testing.assert_array_equal(out, expected)
    pieces = window.pieces
    assert written == sum(p.draft_length for p in pieces)
    # Draft rows of a fresh final chunk are [N - 128, N - 2].
    final = pieces[0]
    assert (final.draft_first, final.end) == (1872, 1999)
