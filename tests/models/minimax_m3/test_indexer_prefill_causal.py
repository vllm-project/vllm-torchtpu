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
"""TPU_MINIMAX_M3_INDEXER_PREFILL_OPT "every" / "causal", interpret mode: the
4-bit MSA indexer's large (prefill) tiles with a body per scored chunk count
and only the all-chunks body's full-group copy variant (every) give the same
candidates bit for bit on the DCP prefill picks path, with four folded index
heads per rank as served. "causal" (each tile scores only the pages its last
row sees) is always on here; the item parses and changes nothing."""

import numpy as np
import pytest

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"
K20 = "TPU_MINIMAX_M3_INDEXER_K20"
BASE = "unpair+chunk16"


def test_parse(monkeypatch):
    monkeypatch.setenv(ENV, "unpair+chunk16+every+causal")
    assert msa_indexer.prefill_opt() == msa_indexer.PrefillOpt(
        unpair=True, chunk=16, every=True, causal=True
    )
    monkeypatch.delenv(ENV, raising=False)
    opt = msa_indexer.prefill_opt()
    assert not opt.every and not opt.causal


@pytest.mark.parametrize("fp8_q", [False, True], ids=["bf16q", "fp8q"])
@pytest.mark.parametrize("opt", ["every", "causal", "every+causal"])
def test_candidates_bitwise(opt, fp8_q, monkeypatch):
    """Chunks whose tiles see 14 to 17 local pages (one or two 16-page
    chunks), a decode row and a short chunk, 128-row large tiles, K20
    "ds+fb" (full-group bodies): the same candidates and caches as BASE."""
    monkeypatch.setattr(t, "Q_LENS", [600, 1, 520])
    monkeypatch.setattr(t, "CTX_LENS", [3500, 40, 300])
    monkeypatch.setattr(t, "PAGES", 64)
    monkeypatch.setattr(t, "TOPK", 4)
    dcp, g = 2, 4
    rng, num_tokens, meta = t._setup(7, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.setenv(K20, "ds+fb")
    if fp8_q:
        monkeypatch.setenv(msa_indexer.INDEXER_V2_ENV, "1")
    else:
        monkeypatch.delenv(msa_indexer.INDEXER_V2_ENV, raising=False)
    monkeypatch.setenv(ENV, BASE)
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(ENV, f"{BASE}+{opt}")
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
