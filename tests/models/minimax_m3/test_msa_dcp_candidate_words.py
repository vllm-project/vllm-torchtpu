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
"""(CPU, interpret) the head-parallel candidate exchange as candidate words:
the slot-major words merge to the token-major lists' selection, and a whole
`_own_selection` over 8 host devices gives the same selection as the lists
exchange."""

import os
import subprocess
import sys
import textwrap

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp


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


@pytest.mark.parametrize("rows", [128, 300, 1024])
@pytest.mark.parametrize("ties,missing", [(False, 0.0), (True, 0.3), (False, 1.0)])
def test_merge_words_matches_lists(rows, ties, missing):
    dcp, topk = 8, 16
    rng = np.random.default_rng(rows + int(ties) + int(10 * missing))
    lists = _lists(
        rng, dcp, rows, topk, ties, missing, msa_dcp.CANDIDATE_WORD_MAX_BLOCKS
    )
    ref = msa_dcp.merge_head_candidates(lists, topk, interpret=True)[:, 0]
    words = msa_dcp.candidate_words(lists, topk).transpose(0, 2, 1)
    assert words.shape == (dcp, 3 * topk // 2, rows)
    got = msa_dcp.merge_candidate_words(words, topk, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


# (384, 2) / (192, 1): shares of 192 tokens, padded to 256 lanes with pad_lanes
@pytest.mark.parametrize(
    "tokens,split", [(1024, 2), (768, 2), (512, 1), (384, 2), (192, 1), (100, 2)]
)
@pytest.mark.parametrize("pad_lanes", [False, True])
def test_send_words_matches_xla(tokens, split, pad_lanes):
    heads, topk = 4, 16
    rng = np.random.default_rng(tokens + split)
    lists = _lists(rng, heads, tokens, topk, True, 0.2, 8192)  # [heads, T, 2K]
    cands = lists.transpose(1, 0, 2).reshape(tokens, heads * 2 * topk)
    got = msa_dcp.send_candidate_words(
        cands, topk, split, interpret=True, pad_lanes=pad_lanes
    )
    part = tokens // split
    if part % 128 and not (pad_lanes and part % 8 == 0):
        assert got is None
        return
    words = msa_dcp.candidate_words(lists, topk).transpose(0, 2, 1)  # [heads, W, T]
    ref = words.reshape(heads, -1, split, part).transpose(0, 2, 1, 3)
    lanes = -(-part // 128) * 128  # padded tokens: zero words
    ref = jnp.pad(ref, ((0, 0), (0, 0), (0, 0), (0, lanes - part)))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref.reshape(got.shape)))


_SPMD = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_heads as H
    dcp, replicas, topk, T = 8, 2, 16, int(sys.argv[1])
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
    outs = []
    for max_blocks in (8192, 2**20):  # words, lists
        f = functools.partial(H._own_selection, dcp=dcp, replicas=replicas, topk=topk,
                              axis="d", interpret=True, max_blocks=max_blocks)
        g = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=P("d"), out_specs=P("d"),
                                  check_vma=False))
        outs.append(np.asarray(g(cands)))
    assert outs[0].shape == (dcp * T, topk), outs[0].shape
    np.testing.assert_array_equal(outs[0], outs[1])
    print("OK")
    """
)


@pytest.mark.parametrize("tokens", [256, 129])
def test_own_selection_words_match_lists(tokens):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.run(
        [sys.executable, "-c", _SPMD, str(tokens)], capture_output=True, text=True,
        env=env, timeout=900,
    )  # fmt: skip
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-3000:]
