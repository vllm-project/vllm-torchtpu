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
"""(CPU, interpret) the head-parallel candidate exchange as candidate words
(TPU_MINIMAX_M3_HP_CANDIDATE_WORDS): the slot-major words merge to the
token-major lists' selection, and a whole `_own_selection` over host devices
gives the same selection as the lists exchange."""

import os
import subprocess
import sys
import textwrap

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

TOPK = 16


def _lists(rng, dcp, rows, topk, ties, missing, max_blocks):
    """[dcp, rows, 2 * topk] packed lists: rank r holds blocks = r mod dcp,
    scores with ties and -inf (missing, block -1) candidates."""
    scores = rng.standard_normal((dcp, rows, topk)).astype(np.float32)
    if ties:
        scores = np.round(scores * 2) / 2
    blocks = np.empty((dcp, rows, topk), np.int32)
    for r in range(dcp):
        for t in range(rows):
            blocks[r, t] = rng.choice(max_blocks // dcp, topk, replace=False) * dcp + r
    miss = rng.random((dcp, rows, topk)) < missing
    scores[miss] = -np.inf
    blocks[miss] = -1
    return msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))


@pytest.mark.parametrize("dcp", [4, 8])
@pytest.mark.parametrize("rows", [128, 300, 1024, 1300])
@pytest.mark.parametrize("ties,missing", [(False, 0.0), (True, 0.3), (False, 1.0)])
def test_merge_words_matches_lists(dcp, rows, ties, missing):
    rng = np.random.default_rng(dcp + rows + int(ties) + int(10 * missing))
    lists = _lists(
        rng, dcp, rows, TOPK, ties, missing, msa_dcp.CANDIDATE_WORD_MAX_BLOCKS
    )
    ref = msa_dcp.merge_head_candidates(lists, TOPK, interpret=True)[:, 0]
    words = msa_dcp.candidate_words(lists, TOPK).transpose(0, 2, 1)
    assert words.shape == (dcp, 3 * TOPK // 2, rows)
    got = msa_dcp.merge_candidate_words(words, TOPK, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def test_merge_words_fault_caught():
    """Word pairs with their halves swapped (a block-id packing fault) are
    caught by the comparison."""
    dcp, rows = 4, 256
    rng = np.random.default_rng(3)
    lists = _lists(rng, dcp, rows, TOPK, True, 0.2, 8192)
    ref = msa_dcp.merge_head_candidates(lists, TOPK, interpret=True)[:, 0]
    words = msa_dcp.candidate_words(lists, TOPK)
    pairs = words[..., TOPK:]
    swapped = (pairs << 16) | jnp.right_shift(pairs.view(jnp.uint32), 16).view(
        jnp.int32
    )
    words = jnp.concatenate([words[..., :TOPK], swapped], axis=-1)
    got = msa_dcp.merge_candidate_words(words.transpose(0, 2, 1), TOPK, interpret=True)
    assert not np.array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("tokens,split", [(1024, 2), (768, 2), (512, 1), (100, 2)])
def test_send_words_matches_xla(tokens, split):
    heads = 4
    rng = np.random.default_rng(tokens + split)
    lists = _lists(rng, heads, tokens, TOPK, True, 0.2, 8192)  # [heads, T, 2K]
    cands = lists.transpose(1, 0, 2).reshape(tokens, heads * 2 * TOPK)
    got = msa_dcp.send_candidate_words(cands, TOPK, split, interpret=True)
    if tokens % (128 * split):
        assert got is None
        return
    words = msa_dcp.candidate_words(lists, TOPK).transpose(0, 2, 1)  # [heads, W, T]
    part = tokens // split
    ref = words.reshape(heads, -1, split, part).transpose(0, 2, 1, 3)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref.reshape(got.shape)))


_SPMD = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_heads as H
    dcp, replicas, T = (int(a) for a in sys.argv[1:4])
    topk = 16
    heads = dcp // replicas
    rng = np.random.default_rng(T)
    scores = np.round(rng.standard_normal((dcp, T, heads, topk)) * 2) / 2
    scores = scores.astype(np.float32)
    blocks = np.empty((dcp, T, heads, topk), np.int32)
    for r in range(dcp):
        for t in range(T):
            for h in range(heads):
                blocks[r, t, h] = rng.choice(1024, topk, replace=False) * dcp + r
    miss = rng.random(scores.shape) < 0.2
    scores[miss] = -np.inf
    blocks[miss] = -1
    cands = msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))
    cands = cands.reshape(dcp * T, heads * 2 * topk)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    cands = jax.device_put(cands, NamedSharding(mesh, P("d")))
    calls, real = [], msa_dcp.merge_candidate_words
    msa_dcp.merge_candidate_words = lambda *a, **k: calls.append(1) or real(*a, **k)
    outs = []
    for flag, max_blocks in (("1", 8192), ("0", 8192), ("1", 2**20)):
        os.environ["TPU_MINIMAX_M3_HP_CANDIDATE_WORDS"] = flag
        f = functools.partial(H._own_selection, dcp=dcp, replicas=replicas, topk=topk,
                              axis="d", interpret=True, max_blocks=max_blocks)
        g = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=P("d"), out_specs=P("d"),
                                  check_vma=False))
        calls.clear()
        outs.append(np.asarray(g(cands)))
        assert bool(calls) == ((flag, max_blocks) == ("1", 8192)), (flag, max_blocks)
    assert outs[0].shape == (dcp * T, topk), outs[0].shape
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[2], outs[1])
    print("OK")
    """
)


@pytest.mark.parametrize("dcp,replicas,tokens", [(4, 2, 256), (4, 2, 129), (8, 2, 256)])
def test_own_selection_words_match_lists(dcp, replicas, tokens):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.run(
        [sys.executable, "-c", _SPMD, str(dcp), str(replicas), str(tokens)],
        capture_output=True, text=True, env=env, timeout=900,
    )  # fmt: skip
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-3000:]
