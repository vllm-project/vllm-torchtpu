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
"""TPU_MINIMAX_M3_INDEXER_DECODE_OPT oneclass + tilepicks on the decode
indexer split (`msa_dcp.split_candidates`), interpret mode: the parts picked
in the decode tiles' rows equal the gathered path's bit for bit (c48 layout:
DCP 4, two KV heads, 2 lanes of 4 index heads; decode, ragged, padded and
large-request steps, several ranks and parts)."""

import jax
import numpy as np
import pytest

from tests.models.minimax_m3.test_msa_index_split import D, TOPK, _caches, _step
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

PAGE_TABLE_COLS = 512  # 256-column part tables: the pages256 decode groups apply
C48 = "noclamp+defer+lanes+ds+spread+pages256+even"


def _parts(monkeypatch, opt, args, kw):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", opt)
    jax.clear_caches()
    return np.asarray(msa_dcp.split_candidates(*args, **kw))


@pytest.mark.parametrize(
    "ctx,q,pad,rank,part",
    [
        ([9000, 41000, 12000, 700], None, 0, 0, 0),  # decode step
        ([9000, 41000, 12000, 700], None, 16, 3, 1),  # padding tokens
        ([30000, 4100, 52000], [5, 8, 3], 0, 1, 0),  # ragged requests
        ([30000, 4100, 52000], [40, 8, 8], 8, 2, 1),  # a 160-row request
        ([60000], None, 0, 0, 1),  # one request
    ],
)
def test_tile_picks_equal_gathered(monkeypatch, ctx, q, pad, rank, part):
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    dcp, g, parts = 4, 2, 2
    rng = np.random.default_rng(len(ctx) + pad + 10 * rank)
    T, real, num_pages, meta = _step(rng, dcp, ctx, PAGE_TABLE_COLS, q, pad)
    _, idx, sc = _caches(rng, num_pages, g, ties=True)
    iq = jax.numpy.asarray(rng.standard_normal((T, g * parts, D)), jax.numpy.bfloat16)
    args = (iq, idx, *meta)
    kw = dict(
        topk=TOPK, init_blocks=0, local_blocks=1, rank=rank, part=part, parts=parts,
        dcp=dcp, cache_heads=g, scale_cache=sc, interpret=True,
    )  # fmt: skip
    # oneclass scores a request of more than 128 rows in the decode tiles
    # (unrounded queries): its picks may move, so it is the reference there.
    large = q is not None and max(q) * g * parts > 128
    base = _parts(monkeypatch, f"{C48}+oneclass" if large else C48, args, kw)[:, :real]
    assert np.isfinite(base[..., :TOPK]).any()
    for opt in ("oneclass", "oneclass+tilepicks"):
        got = _parts(monkeypatch, f"{C48}+{opt}", args, kw)[:, :real]
        np.testing.assert_array_equal(got, base, err_msg=opt)


def test_tilepicks_needs_oneclass(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", f"{C48}+tilepicks")
    with pytest.raises(ValueError):
        msa_indexer.decode_opt()
