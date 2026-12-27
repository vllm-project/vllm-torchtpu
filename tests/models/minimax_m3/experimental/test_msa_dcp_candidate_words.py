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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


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


@pytest.mark.parametrize("tokens", [2048, 3072, 128, 2176])
def test_send_words_runs_match_xla(tokens):
    heads, topk, split, run = 4, 16, 2, 8
    rng = np.random.default_rng(tokens)
    lists = _lists(rng, heads, tokens, topk, True, 0.2, 8192)  # [heads, T, 2K]
    cands = lists.transpose(1, 0, 2).reshape(tokens, heads * 2 * topk)
    got = msa_dcp.send_candidate_words(cands, topk, split, interpret=True, run=run)
    if tokens == 2176:  # no block's share is whole lane tiles or all the tokens
        assert got is None
        return
    words = msa_dcp.candidate_words(lists, topk)  # [heads, T, W]
    ref = jnp.stack(
        [msa_dcp.replica_rows(words[h], j, split, run).T
         for h in range(heads) for j in range(split)]
    )  # fmt: skip
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize(
    "tokens,split,run", [(4096, 2, 8), (8192, 2, 16), (2048, 4, 32)]
)
def test_replica_tokens_are_replica_rows(tokens, split, run):
    """`replica_tokens` names the tokens of `replica_rows`' rows."""
    tok = jnp.arange(tokens, dtype=jnp.int32)
    for j in range(split):
        np.testing.assert_array_equal(
            np.asarray(msa_dcp.replica_tokens(tokens, j, split, run)),
            np.asarray(msa_dcp.replica_rows(tok, j, split, run)),
        )


@pytest.mark.parametrize("rows", [256, 300])
def test_merge_words_slots_match_xla(rows):
    dcp, topk = 8, 16
    rng = np.random.default_rng(rows)
    lists = _lists(rng, dcp, rows, topk, True, 0.3, 8192)
    words = msa_dcp.candidate_words(lists, topk).transpose(0, 2, 1)
    sel = msa_dcp.merge_candidate_words(words, topk, interpret=True)
    base = rng.integers(0, 40, rows).astype(np.int32)
    base[rng.random(rows) < 0.2] = -1
    slots = dict(dcp=dcp, replicas=2, part=37)
    ref = jnp.where(
        (base[:, None] >= 0) & (sel >= 0),
        msa_dcp.buffer_slot(jnp.asarray(base)[:, None], jnp.maximum(sel, 0), **slots),
        -1,
    )
    got = msa_dcp.merge_candidate_words(
        words, topk, interpret=True, slot_base=jnp.asarray(base), slots=slots
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def _bf16_lists(rng, dcp, rows, topk, missing, max_blocks, forced=True):
    """`_lists` whose scores are bf16 values times a positive factor per row
    shared by every rank (the fp8 prefill tiles' scores, `score_bits` 8),
    with many exact ties, forced-score blocks and missing picks."""
    vals = rng.choice(rng.standard_normal(rows).astype(np.float32), (dcp, rows, topk))
    vals = np.asarray(jnp.asarray(vals).astype(jnp.bfloat16).astype(jnp.float32))
    factor = np.exp(rng.uniform(-20, 20, rows)).astype(np.float32)
    scores = (vals * factor[None, :, None]).astype(np.float32)
    if forced:
        scores[:, :, 0] = np.where(rng.random((dcp, rows)) < 0.3, 1e29, scores[:, :, 0])
        scores[:, :, 1] = np.where(rng.random((dcp, rows)) < 0.1, 1e30, scores[:, :, 1])
        scores[:, :, 2] = np.where(rng.random((dcp, rows)) < 0.1, 0.0, scores[:, :, 2])
    blocks = np.empty((dcp, rows, topk), np.int32)
    for r in range(dcp):
        for t in range(rows):
            blocks[r, t] = rng.choice(max_blocks // dcp, topk, replace=False) * dcp + r
    miss = rng.random((dcp, rows, topk)) < missing
    scores[miss] = -np.inf
    blocks[miss] = -1
    return msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))


def _key_words(lists, topk, key_bits):
    """`list_keys` of packed lists ``[..., 2 * topk]``, as int32 bits."""
    blocks = lists[..., topk:].astype(jnp.int32)
    keys = msa_dcp.list_keys(lists[..., :topk], blocks, key_bits)
    return jax.lax.bitcast_convert_type(keys, jnp.int32)


def _key_sorted(lists, topk, key_bits):
    """Packed lists with each list in descending key order, as
    `local_candidates` picks them (the key merge's precondition)."""
    keys = jax.lax.bitcast_convert_type(_key_words(lists, topk, key_bits), jnp.float32)
    order = jnp.argsort(-keys, axis=-1, stable=True)
    scores = jnp.take_along_axis(lists[..., :topk], order, axis=-1)
    blocks = jnp.take_along_axis(lists[..., topk:], order, axis=-1)
    return jnp.concatenate([scores, blocks], axis=-1)


@pytest.mark.parametrize("rows", [128, 300, 1024])
@pytest.mark.parametrize("missing", [0.0, 0.3, 1.0])
def test_merge_keys_match_words(rows, missing):
    dcp, topk, max_blocks = 8, 16, 8192
    key_bits = msa_dcp.candidate_key_bits(8, max_blocks)
    assert key_bits == 13
    rng = np.random.default_rng(rows + int(10 * missing))
    lists = _bf16_lists(rng, dcp, rows, topk, missing, max_blocks)
    lists = _key_sorted(lists, topk, key_bits)
    words = msa_dcp.candidate_words(lists, topk).transpose(0, 2, 1)
    ref = msa_dcp.merge_candidate_words(words, topk, interpret=True)
    keys = _key_words(lists, topk, key_bits).transpose(0, 2, 1)
    got = msa_dcp.merge_candidate_words(keys, topk, interpret=True, key_bits=key_bits)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    base = rng.integers(-5, 40, rows).astype(np.int32)
    slots = dict(dcp=dcp, replicas=2, part=37)
    kw = dict(interpret=True, slot_base=jnp.asarray(base), slots=slots)
    np.testing.assert_array_equal(
        np.asarray(msa_dcp.merge_candidate_words(keys, topk, key_bits=key_bits, **kw)),
        np.asarray(msa_dcp.merge_candidate_words(words, topk, **kw)),
    )


def test_merge_keys_need_few_score_bits():
    # Control: full-precision scores closer than the truncated bits order
    # differently as keys, which is why only `CandidateKeys.exact` steps send
    # keys.
    dcp, topk, key_bits = 8, 16, 13
    scores = np.full((dcp, 128, topk), 1.0, np.float32)
    scores[0, :, 0] = np.nextafter(np.float32(1.0), np.float32(2.0))
    blocks = np.arange(dcp * 128 * topk, dtype=np.int32).reshape(dcp, 128, topk) % 8192
    blocks[0, :, 0] = 8191
    lists = msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))
    lists = _key_sorted(lists, topk, key_bits)
    words = msa_dcp.candidate_words(lists, topk).transpose(0, 2, 1)
    ref = msa_dcp.merge_candidate_words(words, topk, interpret=True)
    keys = _key_words(lists, topk, key_bits).transpose(0, 2, 1)
    got = msa_dcp.merge_candidate_words(keys, topk, interpret=True, key_bits=key_bits)
    assert not np.array_equal(np.asarray(got), np.asarray(ref))


def test_merge_keys_need_sorted_lists():
    # Control: the key merge merges sorted lists, so a list out of key order
    # (not `local_candidates`' output) merges wrong.
    dcp, topk, max_blocks = 8, 16, 8192
    key_bits = msa_dcp.candidate_key_bits(8, max_blocks)
    rng = np.random.default_rng(7)
    lists = _bf16_lists(rng, dcp, 128, topk, 0.0, max_blocks)
    lists = _key_sorted(lists, topk, key_bits)
    words = msa_dcp.candidate_words(lists, topk).transpose(0, 2, 1)
    ref = msa_dcp.merge_candidate_words(words, topk, interpret=True)
    perm = rng.permutation(topk)
    shuffled = jnp.concatenate([lists[..., perm], lists[..., topk + perm]], -1)
    keys = _key_words(shuffled, topk, key_bits).transpose(0, 2, 1)
    got = msa_dcp.merge_candidate_words(keys, topk, interpret=True, key_bits=key_bits)
    assert not np.array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("tokens,split,run", [(1024, 2, 0), (2048, 2, 8), (3072, 2, 8)])
def test_send_keys_match_list_keys(tokens, split, run):
    heads, topk, key_bits = 4, 16, 13
    rng = np.random.default_rng(tokens + run)
    lists = _bf16_lists(rng, heads, tokens, topk, 0.2, 8192)  # [heads, T, 2K]
    cands = lists.transpose(1, 0, 2).reshape(tokens, heads * 2 * topk)
    got = msa_dcp.send_candidate_words(
        cands, topk, split, interpret=True, run=run, key_bits=key_bits
    )
    keys = _key_words(lists, topk, key_bits)  # [heads, T, K]
    if run:
        ref = jnp.stack(
            [msa_dcp.replica_rows(keys[h], j, split, run).T
             for h in range(heads) for j in range(split)]
        )  # fmt: skip
    else:
        part = tokens // split
        ref = keys.transpose(0, 2, 1).reshape(heads, topk, split, part)
        ref = ref.transpose(0, 2, 1, 3).reshape(heads * split, topk, part)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


_SPMD_KEYS = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [os.getcwd()]
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree()
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_dcp_heads as H
    from tests.models.minimax_m3.experimental.test_msa_dcp_candidate_words import (
        _bf16_lists, _key_sorted)
    dcp, replicas, topk, T, run = 8, 2, 16, int(sys.argv[1]), 8
    heads = dcp // replicas
    rng = np.random.default_rng(T)
    # Every rank's lists of every head, in pick order; a row's factor is
    # shared by all.
    lists = _key_sorted(_bf16_lists(rng, dcp * heads, T, topk, 0.2, 8192), topk, 13)
    lists = lists.reshape(heads, dcp, T, 2 * topk).transpose(1, 2, 0, 3)
    cands = lists.reshape(dcp * T, heads * 2 * topk)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    cands = jax.device_put(cands, NamedSharding(mesh, P("d")))
    base = rng.integers(-3, 50, T).astype(np.int32)
    slots = dict(dcp=dcp, replicas=replicas, part=64)
    common = dict(replicas=replicas, topk=topk, axis="d", interpret=True, run=run)

    def words(c, rank):
        own = H._run_split_words(c, **common)
        j = rank[0] % replicas
        sb = msa_dcp.replica_rows(jnp.asarray(base), j, replicas, run)
        return msa_dcp.merge_candidate_words(own, topk, True, slot_base=sb, slots=slots)

    def keyed(exact, c, rank):
        j = rank[0] % replicas
        sb = msa_dcp.replica_rows(jnp.asarray(base), j, replicas, run)
        return H._run_split_keys(c, exact, key_bits=13, slot_base=sb, slots=slots, **common)

    ranks = jax.device_put(jnp.arange(dcp, dtype=jnp.int32), NamedSharding(mesh, P("d")))
    smap = lambda f: jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("d"), P("d")),
                                           out_specs=P("d"), check_vma=False))
    ref = np.asarray(smap(words)(cands, ranks))
    assert (ref >= 0).any() and (ref < 0).any()
    for exact in (True, False):
        got = np.asarray(smap(functools.partial(keyed, jnp.asarray(exact)))(cands, ranks))
        np.testing.assert_array_equal(got, ref)
    print("OK")
    """
)


@pytest.mark.parametrize("tokens", [256, 2048])
def test_run_split_keys_match_words(tokens):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.run(
        [sys.executable, "-c", _SPMD_KEYS, str(tokens)], capture_output=True,
        text=True, env=env, timeout=900,
    )  # fmt: skip
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-3000:]


_SPMD = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree()
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_dcp_heads as H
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
    # Every rank's lists come in pick order (score descending, ties to the
    # lower block; `_own_selection` passes `in_pick_order=True`).
    order = np.lexsort((blocks, -scores), axis=-1)
    scores = np.take_along_axis(scores, order, axis=-1)
    blocks = np.take_along_axis(blocks, order, axis=-1)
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
