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
"""(CPU, interpret) TPU_MINIMAX_M3_INDEXER_UNFOLD_PICKS: `msa_dcp.unfold_picks`
puts the two tile classes' picks back in token order with the gather path's
bits (`msa_dcp._gather_picks`): runs per request and head, clipped columns,
padding tokens, -inf / forced scores and the fp8hl row scale."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp

TOPK = 16


def _case(rng, t, heads, q_lens, pad, n_small, n_large, block_q=(32, 128), clip=0):
    seqs = len(q_lens) + 2  # two empty request slots
    q = np.zeros(seqs, np.int32)
    q[: len(q_lens)] = q_lens
    cu = np.concatenate([[0], np.cumsum(q)]).astype(np.int32)
    assert cu[-1] == t - pad
    seq_lens = (q + 1000).astype(np.int32)
    is_large = jnp.asarray(q > block_q[0])
    classes = []
    for n, bq in zip((n_small, n_large), block_q):
        scores = rng.standard_normal((n, TOPK)).astype(np.float32)
        scores[rng.random((n, TOPK)) < 0.1] = -np.inf
        scores[rng.random((n, TOPK)) < 0.05] = 3e30  # forced
        blocks = rng.integers(-1, 30000, (n, TOPK)).astype(np.int32)
        # Each request's first tile and its first folded row (any values:
        # the clip is part of the contract).
        first_tile = rng.integers(-clip, n // bq + clip, seqs).astype(np.int32)
        tile_start = (
            heads * cu[:-1] + rng.integers(-clip * bq, clip * bq + 1, seqs)
        ).astype(np.int32)
        classes.append(
            msa_dcp._PickClass(
                jnp.asarray(scores), jnp.asarray(blocks), jnp.asarray(first_tile),
                jnp.asarray(tile_start), bq,
            )
        )  # fmt: skip
    return classes, is_large, jnp.asarray(seq_lens), jnp.asarray(cu)


def _both(classes, is_large, seq_lens, cu, t, heads, scale, lanes=False):
    rows, _ = msa._fold_layout(t, heads, seq_lens, cu)
    seq_id, _, _ = msa.token_positions(t, seq_lens, cu)
    seq_of_token = jnp.minimum(seq_id, seq_lens.shape[0] - 1)
    ref = msa_dcp._gather_picks(classes, is_large, rows, seq_of_token, scale, heads, t)
    got = msa_dcp.unfold_picks(
        classes, is_large, cu, scale, heads, t, interpret=True, lanes=lanes
    )
    return np.asarray(ref), np.asarray(got)


CASES = [
    # t, heads, q_lens, pad, n_small, n_large, clip
    (512, 2, [8] * 15 + [380], 12, 640, 1024, 0),  # decodes + a chunk + padding
    (512, 2, [8, 8, 200, 3, 280], 13, 512, 1280, 3),  # clipped columns both ends
    (256, 1, [100, 156], 0, 256, 256, 2),  # one head, no padding
    (384, 4, [40, 300], 44, 384, 768, 1),  # four heads
]


@pytest.mark.parametrize("lanes", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_unfold_picks_bitwise(case, scaled, lanes):
    t, heads, q_lens, pad, n_small, n_large, clip = CASES[case]
    rng = np.random.default_rng(case * 2 + scaled)
    classes, is_large, seq_lens, cu = _case(
        rng, t, heads, q_lens, pad, n_small, n_large, clip=clip
    )
    scale = None
    if scaled:
        scale = jnp.asarray(np.exp(rng.uniform(-3, 3, heads * t)).astype(np.float32))
    assert msa_dcp.unfold_picks_ok(classes, t, heads)
    ref, got = _both(classes, is_large, seq_lens, cu, t, heads, scale, lanes)
    assert ref.shape == got.shape == (t, heads * 2 * TOPK)
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("lanes", [False, True])
def test_unfold_picks_fault_caught(lanes):
    """Swapped classes (a run read from the other class's picks) are caught."""
    t, heads, q_lens, pad, n_small, n_large, clip = CASES[0]
    rng = np.random.default_rng(9)
    classes, is_large, seq_lens, cu = _case(
        rng, t, heads, q_lens, pad, n_small, n_large
    )
    _, got = _both(classes, ~is_large, seq_lens, cu, t, heads, None, lanes)
    ref, _ = _both(classes, is_large, seq_lens, cu, t, heads, None, lanes)
    assert not np.array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("fp8hl", [False, True])
def test_candidates_unfold_bitwise(monkeypatch, fp8hl):
    """`candidates_dcp` with the flag: the gather path's packed candidates bit
    for bit (DCP 4, two folded heads, decode requests and a long chunk)."""
    from tests.models.minimax_m3.test_indexer_fp8hl import BASE_OPT, SERVED, _inputs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    opt = {"TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": BASE_OPT + ("+fp8hl" if fp8hl else "")}
    for key, v in {**SERVED, **opt}.items():
        monkeypatch.setenv(key, v)
    dcp, rank = 4, 1
    args, sc = _inputs(dcp, [300, 8, 140, 8, 56], [34000, 9000, 700, 3000, 5], seed=3)
    _, _, iq, _, _, idx, seq_lens, tables, cu, dist = args
    kw = dict(
        block_size=128, topk=TOPK, init_blocks=1, local_blocks=1, rank=rank,
        dcp=dcp, scale_cache=sc, interpret=True, decode_rows=8,
    )  # fmt: skip
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_UNFOLD_PICKS", flag)
        out[flag] = msa_dcp.candidates_dcp(iq, idx, seq_lens, tables, cu, dist, **kw)
    np.testing.assert_array_equal(
        np.asarray(out["1"]).view(np.uint32), np.asarray(out["0"]).view(np.uint32)
    )


def test_unfold_picks_vmem_bound():
    """The served c48 step takes the kernel; one past its VMEM bound the
    gather."""

    def classes(n_small, n_large):
        return [
            msa_dcp._PickClass(
                jnp.zeros((n, TOPK), jnp.float32), jnp.zeros((n, TOPK), jnp.int32),
                jnp.zeros(4, jnp.int32), jnp.zeros(4, jnp.int32), 128,
            )
            for n in (n_small, n_large)
        ]  # fmt: skip

    assert msa_dcp.unfold_picks_ok(classes(6912, 67584), 8192, 2)
    assert msa_dcp.unfold_picks_ok(classes(6912, 67584), 8192, 2, lanes=True)
    # The lanes kernel's [G * 2 * topk, T] scratch counts against the bound.
    assert msa_dcp.unfold_picks_ok(classes(16384, 147456), 16384, 2)
    assert not msa_dcp.unfold_picks_ok(classes(16384, 147456), 16384, 2, lanes=True)
    assert not msa_dcp.unfold_picks_ok(classes(27648, 270336), 32768, 2)
