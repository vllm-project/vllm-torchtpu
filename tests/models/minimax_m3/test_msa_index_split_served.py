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
"""TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS at served decode-step shapes:
the split scoring's merged candidates (`msa_dcp.split_candidates` +
`split_merge`) against `msa_write_and_candidates_dcp`'s, per rank and DCP
group, on the steps the split takes in the c32 / c48 configs (DCP 2, one KV
head, 4 groups; DCP 4, two KV heads, 2 groups): token buckets with padding
past the last request, MTP verify rows (8 per request), single-row requests
and short prefill chunks in the same step (a mixed step of at most the
split's token limit is not a prefill step), long and short contexts, with
the served indexer options on and off. Interpret mode on CPU; the same file
runs on TPU (``interpret=False``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_indexer

PAGE, D, TOPK = 128, 128, 16
INTERPRET = jax.default_backend() != "tpu"

# The indexer options of the c32 split runs (j-e8a94a4a's server env).
SERVED_ENV = {
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "1024",
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_MSA_MXU_MASK": "1",
}
SERVED_LARGE_PAGES_PER_STEP = 64


def _step(rng, dcp, reqs, bucket, max_seqs, width=0):
    """``reqs``: (context before the step, query rows) per request;
    `width`: block-table columns per request (0: the fewest that fit)."""
    ctx = np.asarray([c for c, _ in reqs])
    q = np.asarray([n for _, n in reqs])
    n = len(reqs)
    real = int(q.sum())
    assert real <= bucket and n < max_seqs
    seq_lens = ctx + q
    logical = -(-seq_lens // (dcp * PAGE))
    pps = max(int(logical.max()) + 1, width)
    num_pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(n):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:n] = seq_lens
    cu = np.full(max_seqs + 1, real, np.int32)
    cu[: n + 1] = np.concatenate([[0], np.cumsum(q)])
    dist = np.array([n, n, n], np.int32)
    meta = tuple(jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist))
    return num_pages, meta, real


def _caches(rng, num_pages, g):
    kv = jnp.asarray(
        rng.integers(0, 256, (num_pages, PAGE // 8, 4, 2 * g * D), np.uint8)
    )
    nib = rng.integers(0, 16, (num_pages, PAGE, D), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, PAGE)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    return kv, idx, sc


def _mixed(rng, decodes, chunks=(), singles=0, long_ctx=()):
    ctx = list(rng.integers(500, 12000, decodes + singles + len(chunks)))
    for i, c in enumerate(long_ctx):
        ctx[i] = c
    reqs = [(int(c), 8) for c in ctx[:decodes]]
    reqs += [(int(c), 1) for c in ctx[decodes : decodes + singles]]
    reqs += [(int(c), n) for c, n in zip(ctx[decodes + singles :], chunks)]
    order = rng.permutation(len(reqs))
    return [reqs[i] for i in order]


CASES = {
    # c32 split window (65..224 tokens), DCP 2.
    "dcp2_decode_pad": (2, dict(decodes=19, long_ctx=(60000,)), 160),
    "dcp2_mixed_chunks": (2, dict(decodes=18, chunks=(40, 17)), 224),
    "dcp2_singles": (2, dict(decodes=12, singles=5, long_ctx=(30000,)), 112),
    "dcp2_chunk_100": (2, dict(decodes=10, chunks=(100,)), 192),
    # A chunk of more than block_q / heads tokens past one large tile of
    # folded rows.
    "dcp2_chunk_190": (2, dict(decodes=3, chunks=(190,)), 224),
    # Short chunks (9..32 tokens: several folded tiles each) and partial
    # verify rows.
    "dcp2_short_chunks": (2, dict(decodes=8, chunks=(9, 12, 16, 17, 24, 31, 32, 2, 5, 7)), 224),
    # A full split window: 28 verify requests.
    "dcp2_full_224": (2, dict(decodes=28, long_ctx=(120000, 70000)), 224),
    # c48 / c64 layouts at DCP 4 (two KV heads per group, 2 groups).
    "dcp4_mixed": (4, dict(decodes=14, chunks=(33,), long_ctx=(50000,)), 160),
}
# The served tables: max_model_len 1M over DCP 2 x 128-token pages.
SERVED_WIDTH = {2: 4096, 4: 2048}


def _split_vs_default(case, env_name, monkeypatch):
    if env_name == "served":
        for k, v in SERVED_ENV.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(
            msa_indexer, "DEFAULT_PAGES_PER_STEP", SERVED_LARGE_PAGES_PER_STEP
        )
    jax.clear_caches()
    dcp, mix, bucket = CASES[case]
    rng = np.random.default_rng(abs(hash((case, env_name))) % 2**32)
    g = dcp // 2
    heads = 4
    groups = heads // g
    reqs = _mixed(rng, **mix)
    width = SERVED_WIDTH[dcp] if env_name == "served" else 0
    num_pages, meta, real = _step(rng, dcp, reqs, bucket, max_seqs=33, width=width)
    sl, tb, cu, dist = meta
    assert not msa_indexer.is_prefill_step(g * bucket, sl.shape[0])
    kw = dict(topk=TOPK, init_blocks=1, local_blocks=1, dcp=dcp, interpret=INTERPRET)
    iq_all = jnp.asarray(rng.standard_normal((bucket, heads, D)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bucket, g, D)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((bucket, D)), jnp.bfloat16)
    mismatches = []
    for r in range(dcp):
        kv, idx, sc = _caches(rng, num_pages, g)
        sc = msa_fp4.with_row0(sc, 2)  # TPU_MINIMAX_M3_KV4_SHARED_SCALES
        served, written = {}, None
        for grp in range(groups):
            out = msa_dcp.msa_write_and_candidates_dcp(
                k, k, iq_all[:, grp * g : (grp + 1) * g], ik, kv, idx, sl, tb, cu,
                dist, rank=r, scale_cache=sc, **kw,
            )  # fmt: skip
            written = written or out[:3]
            served[grp] = np.asarray(out[-1])[:real]
        _, idx_w, sc_w = written
        parts = jnp.stack(
            [
                msa_dcp.split_candidates(
                    iq_all, idx_w, sl, tb, cu, dist, rank=r, part=p,
                    parts=groups, cache_heads=g, scale_cache=sc_w, **kw,
                )  # fmt: skip
                for p in range(groups)
            ]
        )
        for grp in range(groups):
            got = np.asarray(msa_dcp.split_merge(parts, grp, g, TOPK))[:real]
            want = served[grp]
            for h in range(g):
                w = want[:, h * 2 * TOPK : (h + 1) * 2 * TOPK]
                o = got[:, h * 2 * TOPK : (h + 1) * 2 * TOPK]
                for t in range(real):
                    ws = set(w[t, TOPK:][w[t, :TOPK] > -np.inf].astype(int))
                    os_ = set(o[t, TOPK:][o[t, :TOPK] > -np.inf].astype(int))
                    if ws != os_:
                        mismatches.append((r, grp, h, t, sorted(ws ^ os_)))
    return reqs, cu, mismatches


@pytest.mark.parametrize("env_name", ["default", "served"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_split_candidates_served_shapes(case, env_name, monkeypatch):
    reqs, cu, mismatches = _split_vs_default(case, env_name, monkeypatch)
    if mismatches:
        cu = np.asarray(cu)
        tok = sorted({m[3] for m in mismatches})
        seq = sorted({int(np.searchsorted(cu[1:], t, side="right")) for t in tok})
        pytest.fail(
            f"{len(mismatches)} (rank, group, head, token) candidate sets differ; "
            f"tokens {tok[:16]}..., requests {[(s, reqs[s]) for s in seq]}; "
            f"first {mismatches[:3]}"
        )


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    pytest.main([__file__, "-q"])
