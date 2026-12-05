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
"""TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS: the head-parallel calls that the
union inflation sends to the pairs kernel run K27 instead.

- (interpret) `pairs_or_tiles` on the head-parallel call shape with a
  threshold every call clears: the flag gives K27's bits (the tile call with
  K27 on), not the pairs kernel's, within tolerance of the pairs kernel with
  the same -inf pattern; a poisoned cache page fails the same tolerance.
- Off, with K27 off, or with a precision K27 refuses (pv8), the pairs kernel
  runs as before.
- The 4-bit DCP4 op keeps its compiled region's placeholder lists with the
  flag off and on, and traces under ``torch.compile(fullgraph=True)`` with it
  on (the flag and its trace-time line live in the JAX body, which Dynamo
  never runs; the AOT compile at the served buckets shows the line).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_k27 as k27
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as L
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

from test_msa_prefill_k1 import D, INTERPRET, make, oracle  # noqa: E402
from tests.models.minimax_m3.test_dcp_hp_pairs_max_ctx import _op_call  # noqa: E402

FLAG = H.K27_PAIRS_ENV
SPEC = "w64+i4+u4+b1+g1+q3+h1+r1+t1+c2"


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(L, "MAX_FREE", True)
    monkeypatch.setattr(L, "MXU_MASK", True)
    monkeypatch.setattr(L, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.setattr(L, "_DECODE_MAX_TOKENS", 0)
    monkeypatch.setenv(L.K1_ENV, "1")
    monkeypatch.setenv(L.K16_ENV, "1")
    monkeypatch.setenv(L.K19_ENV, "pq")
    monkeypatch.setenv(L.K23_ENV, "srt16")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.01")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PRECISION", "qk8")

    def setup(k27_spec, flag, precision="qk8"):
        for name, value in ((k27.ENV, k27_spec), (FLAG, flag)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PRECISION", precision)
        jax.clear_caches()  # every flag is read when the program is traced

    yield setup
    jax.clear_caches()


def attend_fn(sc):
    return functools.partial(
        L.msa_sparse_attention_lse, sm_scale=1 / np.sqrt(D), block_q=4,
        pages_per_step=64, head=0, scale_cache=sc, k_scale_row=0, v_scale_row=1,
        head_major=True, page_cache_slots=128, page_cache_tile_pages=192,
        step_widths=L.K1_HP_WIDTHS, interpret=INTERPRET,
    )  # fmt: skip


def hp(args, sc):
    """The served head-parallel call: `pairs_or_tiles` around the tile call."""
    o, l = H.pairs_or_tiles(
        attend_fn(sc), *args, sm_scale=1 / np.sqrt(D), scale_cache=sc,
        interpret=INTERPRET,
    )  # fmt: skip
    return np.asarray(o.astype(jnp.float32)), np.asarray(l)


def tile(args, sc):
    o, l = attend_fn(sc)(*args)
    return np.asarray(o.astype(jnp.float32)), np.asarray(l)


def rel(a, b):
    return float(np.sqrt(np.mean((a[0] - b[0]) ** 2)) / np.sqrt(np.mean(b[0] ** 2)))


def close(new, ref):
    """K27's tolerance against the served tile kernel (test_msa_prefill_k27).
    Not against the pairs kernel: that one scores bf16 queries, while K27 and
    the tiles score fp8 ones (TPU_MINIMAX_M3_MSA_PREFILL_PRECISION qk8), a
    ~4% gap on this data that the flag moves the pairs-routed calls across."""
    fin = np.isfinite(ref[1])
    return (
        np.array_equal(fin, np.isfinite(new[1]))
        and np.isfinite(new[0]).all()
        and rel(new, ref) < 1e-2
        and np.max(np.abs(new[1][fin] - ref[1][fin])) < 1e-3
    )


def test_k27_pairs_runs_k27_within_tolerance(served):
    args, sc = make(128, 7)
    served(SPEC, None)
    pairs = hp(args, sc)  # threshold 0.01: the cond takes the pairs kernel
    k27_bits = tile(args, sc)  # the tile call routes to K27
    served(None, None)
    tiles = tile(args, sc)
    served(SPEC, "1")
    new = hp(args, sc)
    assert np.isfinite(pairs[0]).all() and np.abs(pairs[0]).sum() > 0
    assert not np.array_equal(k27_bits[0], tiles[0]), "K27 did not run"
    assert not np.array_equal(pairs[0], k27_bits[0]), "the pairs kernel did not run"
    np.testing.assert_array_equal(new[0], k27_bits[0])
    np.testing.assert_array_equal(new[1], k27_bits[1])
    assert close(new, tiles), rel(new, tiles)
    ora = oracle(args, sc)

    def to_oracle(x):
        return float(np.sqrt(np.mean((x[0] - ora[0]) ** 2)) / np.sqrt(np.mean(ora[0] ** 2)))

    assert to_oracle(new) < 1.2 * to_oracle(tiles) + 1e-3, (to_oracle(new), to_oracle(tiles))
    print("K27_PAIRS rel vs tiles", rel(new, tiles), "vs pairs", rel(new, pairs),
          "oracle new/tiles/pairs", to_oracle(new), to_oracle(tiles), to_oracle(pairs))

    # Poison control: the same check fails when one selected page is wrong.
    q, kv, sel, lp, ll, pt = args
    page = int(np.asarray(pt)[int(np.asarray(sel)[0, 0])])
    bad_kv = kv.at[page].set(kv[page] ^ jnp.uint8(0x88))  # flip both nibbles' sign bits
    served(SPEC, "1")
    bad = hp((q, bad_kv, sel, lp, ll, pt), sc)
    assert not close(bad, tiles), rel(bad, tiles)


@pytest.mark.parametrize(
    "k27_spec, flag, precision",
    [(SPEC, None, "qk8"), (SPEC, "0", "qk8"), (None, "1", "qk8"), (SPEC, "1", "qk8,pv8")],
)
def test_k27_pairs_keeps_pairs(served, k27_spec, flag, precision):
    """Flag off, K27 off, or a call K27 refuses: the pairs kernel's bits."""
    args, sc = make(64, 3)
    served(SPEC, None, precision)
    want = hp(args, sc)
    served(k27_spec, flag, precision)
    got = hp(args, sc)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


def test_k27_pairs_parse(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv(FLAG, raising=False)
    assert not envs.TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS
    monkeypatch.setenv(FLAG, "1")
    assert envs.TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS


# --- compiled-region checks of the DCP4 op (torch_tpu) ---

ENVS = {
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "3.5",
    "TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX": "65536",
    "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG": "8:64::1024",
    "TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_PRECISION": "qk8",
    "TPU_MINIMAX_M3_MSA_PREFILL_K27": "1",
}
NUM_TOKENS = (4096, 8192)  # head-parallel steps (>= HEAD_PARALLEL_MIN_TOKENS)


@pytest.fixture(scope="module")
def dcp_op():
    pytest.importorskip("torch_tpu")
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2)
    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    for k, v in ENVS.items():
        mp.setenv(k, v)
    dcp_mod.get_dcp_group = lambda: ft._Group(shape["dcp"])
    try:
        built = msa_ops.get_msa_dcp_op(
            ft.SCALE * 3.625, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
            fp4=True, decode_rows=8,
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    yield built, shape, ft
    mp.undo()
    msa_ops.get_msa_dcp_op.cache_clear()


def _served_max_free(monkeypatch):
    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(L, "MAX_FREE", True)
    monkeypatch.setattr(L, "MXU_MASK", True)
    monkeypatch.setattr(L, "MAX_FREE_BF16_QUERIES", True)


def test_k27_pairs_keep_placeholders(dcp_op, monkeypatch):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    _served_max_free(monkeypatch)
    fn, make_args = _op_call(dcp_op)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag=FLAG,
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=("", "1"),
    )


def test_k27_pairs_dynamo_fullgraph(dcp_op, monkeypatch):
    _, shape, ft = dcp_op
    _served_max_free(monkeypatch)
    monkeypatch.setenv(FLAG, "1")
    fn, make_args = _op_call(dcp_op)
    num = NUM_TOKENS[0]
    torch._dynamo.reset()
    out = torch.compile(
        lambda *a: fn(*a) + 1, backend="eager", fullgraph=True
    )(*make_args(num))
    assert out.shape == (num, shape["heads"], ft.HEAD_DIM)
