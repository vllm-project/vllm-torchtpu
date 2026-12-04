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
"""TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP (the work-list pairs kernel in the
classic DCP prefill dispatch, over physical page keys) and
TPU_MINIMAX_M3_MSA_DCP_PREFILL_CLASS_ROUTE (interpret mode, CPU)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels import test_minimax_m3_msa_prefill_pairs as v1_t
from tests.models.minimax_m3 import test_msa_index_reuse as reuse_t
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_pairs, msa_dcp

prefill_config = v1_t.prefill_config


def test_env_defaults(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP", raising=False)
    monkeypatch.delenv("TPU_MINIMAX_M3_MSA_DCP_PREFILL_CLASS_ROUTE", raising=False)
    assert envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP == ""
    assert envs.TPU_MINIMAX_M3_MSA_DCP_PREFILL_CLASS_ROUTE is False
    assert msa_dcp.pairs_v2_mode() is None
    for value, mode in (("1", "table"), ("table", "table"), ("spb", "spb"), ("0", None)):
        monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP", value)
        assert msa_dcp.pairs_v2_mode() == mode
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP", "x")
    with pytest.raises(ValueError):
        msa_dcp.pairs_v2_mode()


def test_window_at_c32_shapes():
    """c32 DCP2: 32 seqs x 4096 local blocks = 131072 logical keys do not fit
    the 24-bit (key, token) field at any LSE window; the cache's ~31-39K
    physical pages do (512 tokens up to 32767 pages, then 256). The
    per-call scale table must also fit VMEM; scales_per_block lifts that."""
    win = msa_attention_pairs._max_window
    sup = msa_attention_pairs.supports
    assert not sup(16, 128, 128, 131072, num_pages=31318, return_lse=True)
    for pages, start, table_w in (
        (31318, 512, 512),
        (32767, 512, 512),
        (39000, 256, 256),
        (41568, 256, 128),
        (65535, 256, 0),
        (70000, 128, 0),
    ):
        assert msa_dcp._v2_start_window(pages) == start
        for spb, want in ((False, table_w), (True, start)):
            kw = dict(
                window=start, num_pages=pages, return_lse=True, scales_per_block=spb
            )
            assert win(16, 128, 128, pages, **kw) == want, (pages, spb)
            assert sup(16, 128, 128, pages, **kw) == (want >= 128)


@pytest.mark.parametrize("mode", ["table", "spb"])
@pytest.mark.parametrize(
    "num_heads,num_tokens,q_head_major", [(1, 300, True), (2, 200, False)]
)
def test_v2_matches_reference_and_v1(
    prefill_config, mode, num_heads, num_tokens, q_head_major
):
    x = v1_t._inputs(num_heads, num_tokens, seed=num_heads)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    jax.clear_caches()
    v1_out, v1_lse = v1_t._attend(x, q_head_major)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP", mode)
    jax.clear_caches()
    out, lse = v1_t._attend(x, q_head_major)
    ref_out, ref_lse = v1_t._reference(x)
    seen = np.isfinite(ref_lse)
    assert not seen.all() and seen.any()
    np.testing.assert_array_equal(np.isfinite(lse), seen)
    np.testing.assert_array_equal(out[~seen], 0.0)
    np.testing.assert_allclose(lse[seen], ref_lse[seen], atol=2e-3)
    scale = np.abs(ref_out).max()
    np.testing.assert_allclose(out, ref_out, atol=1e-2 * scale)
    assert np.abs(out - ref_out).max() <= 2 * np.abs(v1_out - ref_out).max()
    np.testing.assert_allclose(lse[seen], v1_lse[seen], atol=2e-3)
    # The v2 path really ran (not v1 under the flag).
    assert not np.array_equal(out, v1_out)


def test_spb_bitwise_vs_table(prefill_config):
    x = v1_t._inputs(2, 200, seed=7)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    got = {}
    for mode in ("table", "spb"):
        prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP", mode)
        jax.clear_caches()
        got[mode] = v1_t._attend(x)
    for a, b in zip(got["table"], got["spb"]):
        np.testing.assert_array_equal(a, b)


def test_unsupported_falls_back_to_v1(prefill_config, monkeypatch):
    x = v1_t._inputs(1, 200, seed=3)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    jax.clear_caches()
    want = v1_t._attend(x)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2_DCP", "1")
    monkeypatch.setattr(msa_attention_pairs, "supports", lambda *a, **k: False)
    jax.clear_caches()
    got = v1_t._attend(x)
    for a, b in zip(want, got):
        np.testing.assert_array_equal(a, b)


def test_physical_keys_packed_table():
    from vllm_torchtpu.models.minimax_m3.kernels import page_table as pt

    table = jnp.asarray(np.random.default_rng(0).permutation(40).astype(np.int32))
    keys = jnp.asarray([[[3, -1, 39]], [[-1, -1, 0]]], jnp.int32)
    local = jnp.asarray([3, -1], jnp.int32)
    for t in (table, pt.pack(table)):
        k, lk = msa_dcp._v2_physical_keys(keys, local, t)
        np.testing.assert_array_equal(
            np.asarray(k), [[[table[3], -1, table[39]]], [[-1, -1, table[0]]]]
        )
        np.testing.assert_array_equal(np.asarray(lk), [table[3], -1])


# --------------------------------------- class route for 1K / 2K chunks (bitwise)
@pytest.mark.parametrize("dcp", [2])
def test_class_route_is_bitwise(monkeypatch, dcp):
    """A prefill-sized step whose heads x tokens is under max_num_seqs x the
    small tile (decode scorer by default) gets the same candidates from the
    tile-class scorer, byte for byte."""
    rng, num_tokens, meta = reuse_t._setup(41, dcp)
    g = 1
    layer = reuse_t._layer(rng, num_tokens, dcp, g, "fp4")
    seq_lens = meta[0]
    assert g * num_tokens <= seq_lens.shape[0] * 64  # decode scorer by default
    monkeypatch.setattr(msa_dcp, "_MIN_CANDIDATE_TOKENS", 64)
    distribution = jnp.asarray([0, 0, len(reuse_t.Q_LENS)], jnp.int32)
    calls = []
    real = msa_dcp._class_candidates

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(msa_dcp, "_class_candidates", counted)
    outs = {}
    for flag in ("0", "1"):
        calls.clear()
        monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DCP_PREFILL_CLASS_ROUTE", flag)
        jax.clear_caches()
        res = []
        for rank in range(dcp):
            out = msa_dcp.msa_write_and_candidates_dcp(
                layer["k"],
                layer["v"],
                layer["iq"],
                layer["ik"],
                layer["kv"][rank],
                layer["index"][rank],
                *meta,
                distribution,
                topk=reuse_t.TOPK,
                rank=rank,
                dcp=dcp,
                scale_cache=layer["scale"][rank],
                interpret=True,
                **reuse_t.CONFIG,
            )
            res.append([np.asarray(o) for o in out])
        outs[flag] = res
        assert bool(calls) == (flag == "1")
    for r in range(dcp):
        for w, x in zip(outs["0"][r], outs["1"][r]):
            if w.dtype.itemsize == 1:
                w, x = w.view(np.uint8), x.view(np.uint8)
            np.testing.assert_array_equal(w, x)
