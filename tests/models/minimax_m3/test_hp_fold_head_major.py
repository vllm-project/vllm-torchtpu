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
"""(CPU, interpret) TPU_MINIMAX_M3_HP_FOLD_HEAD_MAJOR: index queries folded
straight from a group gather's head-major rows (`msa.fold_head_major`, the
bf16 ``[G, T, 3D]`` gather and the 4-bit gather's index-query rows) give the
token-major fold's rotated rows and the same candidates, bit for bit."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.test_indexer_fp8hl import BASE_OPT, SERVED, _inputs
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_fp4, msa_indexer

D = 128


def _sources(iq, rng, reps=2, extra=48):
    """`msa.HeadMajorQueries` of token-major ``iq [T, G, D]`` in both gather
    forms: bf16 ``[G, T, 3D]`` (lanes 2D..3D) and 4-bit-gather-like blocks
    (rank ``h * reps + j``: part ``j`` of head ``h`` in rows ``[0, T /
    reps)``, then noise rows)."""
    t, g, _ = iq.shape
    hm = iq.transpose(1, 0, 2)
    noise = jnp.asarray(rng.standard_normal((g, t, 2 * D)), iq.dtype)
    kvq = jnp.concatenate([noise, hm], axis=-1)
    bf16 = msa.HeadMajorQueries(kvq.reshape(g * t, 3 * D), t, g, 1, t, 2 * D)
    part = t // reps
    blocks = hm.reshape(g * reps, part, D)
    pad = jnp.asarray(rng.standard_normal((g * reps, extra, D)), iq.dtype)
    rows = jnp.concatenate([blocks, pad], axis=1)
    packed = msa.HeadMajorQueries(rows.reshape(-1, D), t, g, reps, part + extra, 0)
    return {"bf16": bf16, "packed": packed}


def _layout(t, decodes=15, rows=8, chunk_start=114596, pad=0):
    """The mixed step: `decodes` requests of `rows` rows, then one chunk;
    `pad` padding tokens after the last request; one empty request slot."""
    q = [rows] * decodes + [t - rows * decodes - pad]
    seq = [198538] * decodes + [chunk_start + q[-1]]
    seq_lens = np.zeros(len(q) + 1, np.int32)
    seq_lens[: len(q)] = seq
    cu = np.full(len(q) + 2, t - pad, np.int32)
    cu[: len(q) + 1] = np.concatenate([[0], np.cumsum(q)])
    return jnp.asarray(seq_lens), jnp.asarray(cu)


@pytest.mark.parametrize(
    "t,k23,pad", [(4096, "srt64+rot", 0), (4096, "srt64+rot", 24), (1024, "0", 8)]
)
@pytest.mark.parametrize("form", ["bf16", "packed"])
def test_fold_head_major_rows_bitwise(monkeypatch, t, k23, pad, form):
    """The rotated folded rows: Pallas rotation (K23 "rot", T >= 4096) and the
    XLA dot, 8-row decode requests, a chunk and padding tokens."""
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_K23", k23)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    rng = np.random.default_rng(t + pad)
    iq = jnp.asarray(rng.standard_normal((t, 2, D)), jnp.bfloat16)
    seq_lens, cu = _layout(t, pad=pad)
    ref, ref_rows = msa.fold_index_heads(msa_fp4.rotate_queries(iq), seq_lens, cu)
    src = dataclasses.replace(_sources(iq, rng)[form], rotate=True)
    assert msa.fold_segments_ok(src)  # the segment copies, not the gather
    got, rows = msa.fold_head_major(src, seq_lens, cu, interpret=True)
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(ref_rows))
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(src.token_major()).view(np.uint16),
        np.asarray(msa_fp4.rotate_queries(iq)).view(np.uint16),
    )


def test_fold_head_major_fault_caught():
    """A head-major source read with the wrong replica split is caught."""
    t = 1024
    rng = np.random.default_rng(1)
    iq = jnp.asarray(rng.standard_normal((t, 2, D)), jnp.bfloat16)
    seq_lens, cu = _layout(t)
    ref, _ = msa.fold_index_heads(iq, seq_lens, cu)
    bad = dataclasses.replace(_sources(iq, rng)["packed"], reps=1)
    got, _ = msa.fold_head_major(bad, seq_lens, cu, interpret=True)
    assert not np.array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("form", ["bf16", "packed"])
def test_candidates_head_major_bitwise(monkeypatch, form):
    """`candidates_dcp` over `msa.HeadMajorQueries`: the token-major index
    queries' packed candidates bit for bit (DCP 4, two folded heads, the c48
    indexer items)."""
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    opt = {"TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": BASE_OPT + "+fp8hl"}
    for key, v in {**SERVED, **opt}.items():
        monkeypatch.setenv(key, v)
    dcp, rank = 4, 3
    args, sc = _inputs(dcp, [300, 8, 140, 8], [34000, 9000, 700, 3000], seed=7)
    _, _, iq, _, _, idx, seq_lens, tables, cu, dist = args
    kw = dict(
        block_size=128, topk=16, init_blocks=1, local_blocks=1, rank=rank, dcp=dcp,
        scale_cache=sc, interpret=True, decode_rows=8,
    )  # fmt: skip
    ref = msa_dcp.candidates_dcp(iq, idx, seq_lens, tables, cu, dist, **kw)
    src = _sources(iq, np.random.default_rng(2))[form]
    got = msa_dcp.candidates_dcp(src, idx, seq_lens, tables, cu, dist, **kw)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(ref).view(np.uint32)
    )


def test_fold_segments_bounds():
    """The served c48 fold takes the segment copies; a fold past the kernel's
    VMEM bound, or lanes past the rows, takes the gather."""

    def queries(t, g, width=3 * D, lane0=2 * D):
        rows = jnp.zeros((g * t, width), jnp.bfloat16)
        return msa.HeadMajorQueries(rows, t, g, 1, t, lane0)

    assert msa.fold_segments_ok(queries(8192, 2))
    assert not msa.fold_segments_ok(queries(16384, 2))
    assert not msa.fold_segments_ok(queries(1024, 2, width=D, lane0=D))
