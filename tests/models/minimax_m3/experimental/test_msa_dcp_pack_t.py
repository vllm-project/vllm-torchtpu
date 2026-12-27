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
"""(CPU, interpret) the prefill candidate glue of `msa_dcp._class_candidates`:
the Pallas pack of the transposed picks, bit for bit against XLA's
transpose + `pack_candidates`, the runs of rows copied to their tokens
against a gather, a whole prefill step's packed candidates against the XLA
packing (also on the dcp_prefill_keys path), and the small tile class under
its cond against the unconditional form."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_fp4


@pytest.fixture(autouse=True)
def _picks_v2(monkeypatch):
    """The r5 prefill picks (`_class_candidates_v2`, idx_prefill_picks_v2)."""
    model_plan.pin_value("idx_prefill_picks_v2", "1", monkeypatch)


@pytest.mark.parametrize("rows,live", [(4096, 4096), (6144, 2049), (3072, 1)])
def test_pack_candidates_t_matches_xla(rows, live):
    topk, tail = 16, 24
    rng = np.random.default_rng(rows + live)
    s = jnp.asarray(rng.standard_normal((topk, rows)), jnp.float32)
    b = jnp.asarray(rng.integers(-1, 8192, (topk, rows)), jnp.int32)
    got = msa_dcp.pack_candidates_t(
        s, b, jnp.int32(live), tail_rows=tail, interpret=True
    )
    assert got.shape == (rows // 4 + tail, 128)
    ref = msa_dcp.pack_candidates(s.T, b.T).reshape(-1, 128)
    # Only the row blocks holding the live rows are written.
    block = next(r for r in msa_dcp._PACK_T_ROWS if rows % r == 0)
    n = -(-live // block) * block // 4
    np.testing.assert_array_equal(
        np.asarray(got[:n]).view(np.uint32), np.asarray(ref[:n]).view(np.uint32)
    )


def test_pack_candidates_t_untiled():
    s = jnp.zeros((16, 1536), jnp.float32)
    assert msa_dcp.pack_candidates_t(s, s.astype(jnp.int32), jnp.int32(1)) is None


@pytest.mark.parametrize(
    "lens,gap",
    [
        ([2048], 0),  # one run from row 0: a copy
        ([700, 0, 301, 0, 1, 517], 37),  # gaps between runs, empty runs
        ([3, 250, 5, 0], 5),  # short runs, unaligned rows
    ],
)
def test_gather_row_runs_matches_gather(lens, gap):
    """Runs of rows (with gaps between them, as tile padding leaves) land at
    their rows, bit for bit a gather."""
    rng = np.random.default_rng(len(lens))
    lens = np.array(lens, np.int32)
    src = (np.cumsum(lens + gap) - lens).astype(np.int32)
    dst = (np.cumsum(lens) - lens).astype(np.int32)
    num_x = int(src[-1] + lens[-1]) + 9
    x = jnp.asarray(rng.standard_normal((num_x, 128)), jnp.float32)
    got = msa_dcp.gather_row_runs(
        x, tuple(map(jnp.asarray, (src, lens, dst))), int(lens.sum()), interpret=True
    )
    rows = np.concatenate([np.arange(n) + a for a, n in zip(src, lens)])
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(x)[rows].view(np.uint32)
    )


def _step(dcp, q_lens, rng):
    page, d = 128, 128
    q_lens = np.array(q_lens)
    ctx = np.array([5000, 9000, 700, 3000])[: len(q_lens)]
    reqs, g = len(q_lens), dcp // 2
    t = int(q_lens.sum())
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * page))
    max_seqs = reqs + 1
    pps = int(logical.max()) + 1
    num_pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, t, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    dist = np.array([0, 0, reqs], np.int32)
    kv = jnp.asarray(
        rng.integers(0, 256, (num_pages, page // 8, 4, 2 * g * d), np.uint8)
    )
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, page)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]

    def run():
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, k, iq, ik, kv, idx, *meta, topk=16, init_blocks=1, local_blocks=1,
            rank=1, dcp=dcp, scale_cache=sc, interpret=True,
        )  # fmt: skip
        return np.asarray(out[-1])

    return t, g, run


@pytest.mark.parametrize(
    "dcp,q_lens",
    [
        (8, [700, 9, 140, 3]),  # small and large requests, packed in Pallas
        (8, [700, 300, 140]),  # large requests only
        (4, [300, 9, 140, 3]),  # 64-lane rows: XLA's packing
    ],
)
def test_class_candidates_pack_matches_xla(monkeypatch, dcp, q_lens):
    # The served large tiles (1024 rows): the pack's row blocks tile them.
    model_plan.pin_value("kv4_indexer_large_block_q", 1024, monkeypatch)
    rng = np.random.default_rng(dcp + len(q_lens))
    t, g, run = _step(dcp, q_lens, rng)
    packs = []
    pack_t = msa_dcp.pack_candidates_t
    monkeypatch.setattr(
        msa_dcp,
        "pack_candidates_t",
        lambda *a, **kw: packs.append(pack_t(*a, **kw)) or packs[-1],
    )
    got = run()
    assert got.shape == (t, g * 2 * 16)
    assert (dcp == 8) == any(p is not None for p in packs)
    monkeypatch.setattr(msa_dcp, "pack_candidates_t", lambda *a, **kw: None)
    ref = run()
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("q_lens", [[300, 200, 140], [300, 9, 140, 3]])
def test_small_class_cond_matches_unconditional(monkeypatch, q_lens):
    """The small tile class runs under a cond (skipped in a step with no
    small request); "nocat" scores it unconditionally."""
    rng = np.random.default_rng(len(q_lens))
    _, _, run = _step(4, q_lens, rng)
    outs = []
    for spec in ("", "nocat"):
        model_plan.pin_value("k29_glue", spec or None, monkeypatch)
        outs.append(run())
    np.testing.assert_array_equal(outs[0].view(np.uint32), outs[1].view(np.uint32))


@pytest.mark.parametrize(
    "dcp,q_lens,large_q",
    [
        (8, [700, 9, 140, 3], 1024),
        (8, [700, 300, 140], 1024),
        (4, [300, 9, 140, 3], None),
        (8, [5000, 2000, 1200], 1024),  # past 6144 tokens: whole-tile picks
    ],
)
def test_picks_v2_match_v1(monkeypatch, dcp, q_lens, large_q):
    """idx_prefill_picks_v2 (r5 copy) = the default `_class_candidates`, bit
    for bit."""
    if large_q:
        model_plan.pin_value("kv4_indexer_large_block_q", large_q, monkeypatch)
    v2 = []
    real = msa_dcp._class_candidates_v2
    monkeypatch.setattr(
        msa_dcp, "_class_candidates_v2", lambda *a, **kw: v2.append(1) or real(*a, **kw)
    )
    rng = np.random.default_rng(dcp * 3 + len(q_lens))
    _, _, run = _step(dcp, q_lens, rng)
    got = run()
    assert v2
    model_plan.pin_value("idx_prefill_picks_v2", "0", monkeypatch)
    ref = run()
    assert len(v2) == 1
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize(
    "dcp,q_lens",
    [
        (8, [700, 9, 140, 3]),  # small and large requests, packed in Pallas
        (8, [700, 300, 140]),  # large requests only
        (8, [1, 1500, 3]),  # small requests around a large one
        (4, [300, 9, 140, 3]),  # 64-lane rows: XLA's packing
    ],
)
def test_keys_class_candidates_pack_matches_xla(monkeypatch, dcp, q_lens):
    """dcp_prefill_keys (`_class_candidates_keys`): the transposed pack
    against XLA's packing."""
    model_plan.pin_value("dcp_prefill_keys", "1", monkeypatch)
    # The served large tiles (1024 rows): the pack's row blocks tile them.
    model_plan.pin_value("kv4_indexer_large_block_q", "1024", monkeypatch)
    rng = np.random.default_rng(dcp + len(q_lens))
    t, g, run = _step(dcp, q_lens, rng)
    packs = []
    pack_t = msa_dcp.pack_candidates_t
    monkeypatch.setattr(
        msa_dcp,
        "pack_candidates_t",
        lambda *a, **kw: packs.append(pack_t(*a, **kw)) or packs[-1],
    )
    got = run()
    assert got.shape == (t, g * 2 * 16)
    assert (dcp == 8) == any(p is not None for p in packs)
    monkeypatch.setattr(msa_dcp, "_pack_t_rows", lambda num_rows: None)
    ref = run()
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize(
    "dcp,q_lens",
    [(4, [300, 200, 140]), (4, [300, 9, 140, 3]), (8, [1, 700, 3, 300])],
)
def test_keys_small_class_cond_matches_unconditional(monkeypatch, dcp, q_lens):
    """dcp_prefill_keys: the small tile class runs under a cond (skipped in a
    step with no small request) and the tokens' rows come by runs; "nocat"
    scores it unconditionally and gathers each token's row."""
    model_plan.pin_value("dcp_prefill_keys", "1", monkeypatch)
    model_plan.pin_value("kv4_indexer_large_block_q", "1024", monkeypatch)
    rng = np.random.default_rng(len(q_lens))
    _, _, run = _step(dcp, q_lens, rng)
    outs = []
    for spec in ("", "nocat"):
        model_plan.pin_value("k29_glue", spec, monkeypatch)
        outs.append(run())
    np.testing.assert_array_equal(outs[0].view(np.uint32), outs[1].view(np.uint32))
