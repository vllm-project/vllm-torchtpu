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
"""(CPU, interpret) TPU_MINIMAX_M3_DCP_CANDIDATES_T: the unfold kernel's
tokens-minor lists (`msa_dcp.unfold_picks` transposed) and the merge with the
tokens on lanes (`msa_dcp.merge_candidates_t`) give the token-major path's
candidates and selection bit for bit, and the DCP 2 attend+merge program
(`msa_dcp.attend_and_merge`) its output."""

import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3 import test_indexer_unfold_picks as unfold_t
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

TOPK = 16


def _packed(rng, dcp, t, heads, missing=0.15):
    """Every rank's packed lists ``[dcp, T, G * 2 * topk]``: coarse scores
    (many exact ties) sorted descending, distinct blocks (rank r holds blocks
    = r mod dcp), missing picks (-inf, -1) at the end."""
    c = np.zeros((dcp, t, heads * 2 * TOPK), np.float32)
    for r in range(dcp):
        for g in range(heads):
            s = -np.sort(-np.round(rng.standard_normal((t, TOPK)) * 4) / 4, axis=1)
            b = np.stack([rng.choice(500, TOPK, replace=False) for _ in range(t)])
            b = (b * dcp + r).astype(np.float32)
            gone = np.sort(rng.random((t, TOPK)) < missing, axis=1)
            s = np.where(gone, -np.inf, s).astype(np.float32)
            b = np.where(gone, -1.0, b).astype(np.float32)
            c[r, :, g * 2 * TOPK : (g + 1) * 2 * TOPK] = np.concatenate([s, b], 1)
    return c


def _oracle(c, ties_high=False):
    """Selection ``[T, G, topk]``: score descending, ties to the lower block
    (`ties_high`: to the higher, a fault), -1 past the real candidates."""
    dcp, t, width = c.shape
    out = np.full((t, width // (2 * TOPK), TOPK), -1, np.int32)
    for g in range(width // (2 * TOPK)):
        base = g * 2 * TOPK
        s = np.concatenate([c[r, :, base : base + TOPK] for r in range(dcp)], 1)
        b = np.concatenate(
            [c[r, :, base + TOPK : base + 2 * TOPK] for r in range(dcp)], 1
        )
        for i in range(t):
            real = s[i] > -np.inf
            key = -b[i][real] if ties_high else b[i][real]
            order = np.lexsort((key, -s[i][real]))[:TOPK]
            out[i, g, : len(order)] = b[i][real][order]
    return out


@pytest.mark.parametrize("dcp,heads", [(2, 1), (2, 2), (4, 1)])
def test_merge_candidates_t_bitwise(dcp, heads):
    c = _packed(np.random.default_rng(dcp * 10 + heads), dcp, 256, heads)
    ref = msa_dcp.merge_head_candidates(jnp.asarray(c), TOPK, interpret=True)
    got = msa_dcp.merge_candidates_t(jnp.asarray(c.transpose(0, 2, 1)), TOPK)
    ref, got = np.asarray(ref), np.asarray(got)
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(got, _oracle(c))
    # The ties are real: ties to the higher block select differently.
    assert not np.array_equal(got, _oracle(c, ties_high=True))


@pytest.mark.parametrize("case", range(len(unfold_t.CASES)))
def test_unfold_transposed_bitwise(case):
    t, heads, q_lens, pad, n_small, n_large, clip = unfold_t.CASES[case]
    rng = np.random.default_rng(100 + case)
    classes, is_large, seq_lens, cu = unfold_t._case(
        rng, t, heads, q_lens, pad, n_small, n_large, clip=clip
    )
    scale = jnp.asarray(np.exp(rng.uniform(-3, 3, heads * t)).astype(np.float32))
    ref, _ = unfold_t._both(classes, is_large, seq_lens, cu, t, heads, scale)
    got = msa_dcp.unfold_picks(
        classes, is_large, cu, scale, heads, t, interpret=True, lanes=True,
        transposed=True,
    )  # fmt: skip
    assert got.shape == ref.shape
    np.testing.assert_array_equal(np.asarray(got).view(np.uint32), ref.view(np.uint32))


_SPMD = r"""
import os, sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
from tests.kernels import test_minimax_m3_msa_prefill_pairs as t
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as lse_mod
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_prefill_pairs

msa_dcp._MIN_CANDIDATE_TOKENS = 64
msa_dcp.DCP_SMALL_BATCH_TOKENS = 64
lse_mod.PREFILL_PAGE_CACHE_SLOTS = 512
lse_mod.PREFILL_PAGES_PER_STEP = 32
lse_mod.PREFILL_BLOCK_Q = 16
lse_mod.PAGE_CACHE_TILE_PAGES = 64
lse_mod.MAX_FREE = True
lse_mod.MAX_FREE_BF16_QUERIES = True
msa_prefill_pairs.CHUNK_TOKENS = 128
os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS"] = "0.001"
os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC"] = "1"
dcp, num_tokens = 2, 300
x = t._inputs(1, num_tokens, seed=60)
y = t._inputs(1, num_tokens, seed=61)  # rank 1's cache
q_hm = x["q"].transpose(1, 0, 2)
# Each rank's candidates: its blocks of the selection (rank b % 2 holds
# logical block b) with coarse scores (ties), padded with (-inf, -1).
sel = np.asarray(x["sel"]).reshape(num_tokens, t.TOPK)
rng = np.random.default_rng(3)
score = np.round(rng.standard_normal(sel.shape) * 2) / 2
cands = []
for r in range(dcp):
    mine = (sel >= 0) & (sel % dcp == r)
    s = np.where(mine, score, -np.inf)
    order = np.lexsort((np.where(mine, sel, 1 << 30), -s), axis=1)
    s = np.take_along_axis(s, order, 1)
    b = np.where(np.isfinite(s), np.take_along_axis(sel, order, 1), -1)
    cands.append(np.concatenate([s, b], 1).astype(np.float32))
tables = jnp.asarray(x["table"][: t.PAGES // dcp])
mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
sh, rep = P("dcp"), P()
had = jnp.asarray(msa_fp4.hadamard(t.D), jnp.bfloat16)
args = (
    jnp.arange(dcp, dtype=jnp.int32), q_hm, jnp.concatenate([x["kv"], y["kv"]]),
    jnp.asarray(np.concatenate(cands)), x["seq_lens"], tables, x["cu_q_lens"],
    jnp.concatenate([x["sc"], y["sc"]]), had,
)

def run():
    jax.clear_caches()
    out = jax.shard_map(
        lambda *a: msa_dcp.attend_and_merge(*a, axis="dcp", dcp=dcp,
            sm_scale=t.D**-0.5, topk=t.TOPK, interpret=True),
        mesh=mesh, in_specs=(sh,) * 4 + (rep,) * 3 + (sh, rep),
        out_specs=sh, check_vma=False)(*args)
    return np.asarray(out.astype(jnp.float32))

os.environ.pop("TPU_MINIMAX_M3_DCP_CANDIDATES_T", None)
base = run()
assert np.isfinite(base).all() and np.abs(base).max() > 0
os.environ["TPU_MINIMAX_M3_DCP_CANDIDATES_T"] = "1"
got = run()
assert np.array_equal(got, base)
print("OK")
"""


def test_attend_and_merge_candidates_t_spmd():
    """The DCP 2 attend+merge SPMD program on a 2-device CPU platform (a
    subprocess: the device count is fixed at JAX start-up): with the flag
    the output is the default program's bit for bit."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=2",
        PYTHONPATH=f"{root}:{root}/src",
    )
    res = subprocess.run(
        [sys.executable, "-c", _SPMD], cwd=root, env=env, capture_output=True,
        text=True, timeout=1500,
    )  # fmt: skip
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]
