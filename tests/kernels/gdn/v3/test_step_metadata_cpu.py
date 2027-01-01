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
"""CPU tests: the GDN v3 step metadata is bit-identical to its gather form.

`compute_per_seq_metadata` and `decode.pack_metadata` build the kernels' SMEM
metadata from compares and selects instead of jnp.roll, jnp.repeat and
gathers. The references below are those gather forms; every leaf must match
them exactly, tiles and sequences past the step's included, for decode-only,
mixed and padded steps, prefix-cache resumes (read offsets), speculative
checkpoint windows and internal prefill checkpoints.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.gdn.v3 import config, decode, memory_ref, metadata


def _cfg(batch_size: int, tile_size: int) -> config.GDNConfig:
    f32 = jnp.float32.dtype
    return config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=f32, act_out=f32, compute=f32, recurrent_state=f32, conv_state=f32
        ),
        batch_size=batch_size,
        dim_size=3072,
        kernel_size=4,
        tile_size=tile_size,
        num_kq_heads=8,
        num_v_heads=8,
        kq_head_dim=128,
        v_head_dim=128,
        attention_mode=config.AttentionMode.KDA,
    )


def _reference_per_seq_metadata(
    cfg,
    seq_lens,
    query_start_loc,
    state_indices,
    read_offsets,
    start_seq,
    end_seq,
    ckpt_indices=None,
    prefill_ckpt_offsets=None,
    prefill_ckpt_indices=None,
):
    """The gather form: jnp.roll, jnp.repeat, then gathers by sequence."""
    max_seqs = seq_lens.size
    max_tokens = cfg.batch_size
    all_seqs = jnp.arange(max_seqs)
    max_tiles = min(max_tokens, max_tokens // cfg.chunk_size + 2 * max_seqs)
    all_tiles = jnp.arange(max_tiles)
    roll = lambda x: jnp.roll(x, shift=-start_seq, axis=0)  # noqa: E731
    query_start_loc, seq_lens = roll(query_start_loc), roll(seq_lens)
    state_indices, read_offsets = roll(state_indices), roll(read_offsets)
    if ckpt_indices is not None:
        ckpt_indices = roll(ckpt_indices)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    query_lens = jnp.where(all_seqs < end_seq - start_seq, query_lens, 0)
    ckpt_row = ckpt_index = split_row = pre_tiles = None
    if prefill_ckpt_offsets is not None:
        offsets, ckpt_index = metadata.mask_prefill_ckpt_requests(
            roll(prefill_ckpt_offsets), roll(prefill_ckpt_indices), query_lens
        )
        split_row = query_start_loc[:-1] + offsets
        ckpt_row = jnp.where(offsets > 0, split_row, -1)
        pre_tiles = pl.cdiv(offsets, cfg.chunk_size)
        num_tiles = pre_tiles + pl.cdiv(query_lens - offsets, cfg.chunk_size)
    else:
        num_tiles = pl.cdiv(query_lens, cfg.chunk_size)
    start_p = jnp.cumulative_sum(num_tiles, include_initial=True)
    s_idx = jnp.repeat(all_seqs, num_tiles, total_repeat_length=max_tiles)
    t_id = all_tiles - start_p[s_idx]
    if split_row is not None:
        pre = t_id < pre_tiles[s_idx]
        seg_start = jnp.where(pre, query_start_loc[s_idx], split_row[s_idx])
        seg_end = jnp.where(pre, split_row[s_idx], query_start_loc[s_idx + 1])
        seg_t = jnp.where(pre, t_id, t_id - pre_tiles[s_idx])
        r_base = seg_start + seg_t * cfg.chunk_size
        r_size = jnp.minimum(seg_end - r_base, cfg.tile_size)
    else:
        r_base = query_start_loc[s_idx] + t_id * cfg.chunk_size
        r_size = jnp.minimum(query_start_loc[s_idx + 1] - r_base, cfg.tile_size)
    return memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=num_tiles.sum(),
        p_id_to_s_idx=s_idx,
        p_id_to_r_base=r_base,
        p_id_to_r_size=r_size,
        p_id_is_first_tile=t_id == 0,
        p_id_is_last_tile=t_id == (num_tiles[s_idx] - 1),
        s_idx_has_initial_state=(seq_lens - query_lens) > 0,
        s_idx_to_state_indices=state_indices,
        s_idx_to_read_offset=read_offsets,
        s_idx_to_ckpt_indices=ckpt_indices,
        s_idx_to_prefill_ckpt_row=ckpt_row,
        s_idx_to_prefill_ckpt_index=ckpt_index,
    )


def _reference_pack_metadata(
    seq_lens, query_start_loc, read_offsets, ckpt_indices, end_seq
):
    all_seqs = jnp.arange(seq_lens.size)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    rows = [
        ckpt_indices[all_seqs, read_offsets],
        ckpt_indices[:, 0],
        query_start_loc[:-1],
        jnp.where(all_seqs < end_seq, query_lens, 0),
        (seq_lens - query_lens) > 0,
    ]
    return jnp.concat(
        [jnp.reshape(end_seq, (1,))] + [r.astype(jnp.int32) for r in rows]
    ).astype(jnp.int32)


def _step(rng, max_seqs, max_tokens, chunk, kind, window, with_prefill_ckpt):
    """Random metadata inputs for one step: decodes first, then prefills."""
    if kind == "decode":
        num_decode = num_seqs = int(rng.integers(1, max_seqs + 1))
    else:
        num_seqs = int(rng.integers(1, max_seqs + 1))
        num_decode = int(rng.integers(0, num_seqs + 1))
    query_lens = np.ones(num_seqs, np.int64)
    if num_seqs > num_decode:
        budget = max_tokens - num_decode
        cuts = np.sort(rng.integers(0, budget + 1, num_seqs - num_decode - 1))
        query_lens[num_decode:] = np.maximum(
            np.diff(np.concatenate([[0], cuts, [budget]])), 1
        )
        while query_lens.sum() > max_tokens:
            query_lens[np.argmax(query_lens)] -= 1
    qsl = np.zeros(max_seqs + 1, np.int32)
    qsl[1 : num_seqs + 1] = np.cumsum(query_lens)
    # Padded rows repeat the last offset, or hold stale values.
    qsl[num_seqs + 1 :] = (
        qsl[num_seqs]
        if rng.random() < 0.7
        else rng.integers(0, max_tokens + 1, max_seqs - num_seqs)
    )
    seq_lens = rng.integers(0, 9000, max_seqs).astype(np.int32)
    # Fresh prefills (no prior state) and prefix-cache resumes.
    fresh = rng.random(num_seqs) < 0.3
    seq_lens[:num_seqs] = np.where(
        fresh, query_lens, query_lens + rng.integers(1, 5000, num_seqs)
    )
    state_indices = rng.permutation(np.arange(1, 4 * max_seqs + 1))[:max_seqs]
    read_offsets = rng.integers(0, window, max_seqs)
    ckpt_indices = state_indices[:, None] + np.arange(window)[None, :]
    if rng.random() < 0.5:
        ckpt_indices = rng.integers(1, 10000, (max_seqs, window))
    dist = np.array([num_decode, num_seqs, num_seqs], np.int32)
    args = dict(
        seq_lens=seq_lens,
        query_start_loc=qsl,
        state_indices=state_indices,
        read_offsets=read_offsets,
        start_seq=dist[0],
        end_seq=dist[-1],
        ckpt_indices=ckpt_indices,
    )
    if with_prefill_ckpt:
        args["prefill_ckpt_offsets"] = rng.integers(-2 * chunk, 3 * chunk, max_seqs)
        args["prefill_ckpt_indices"] = rng.integers(-1, 100, max_seqs)
    return {k: jnp.asarray(v, jnp.int32) for k, v in args.items()}


def _assert_same(new, ref):
    new_leaves, new_tree = jax.tree.flatten(new)
    ref_leaves, ref_tree = jax.tree.flatten(ref)
    assert new_tree == ref_tree
    for a, b in zip(new_leaves, ref_leaves):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# (max_seqs, max_tokens, chunk): the served decode-shaped programs (bucket ==
# request rows, 16-row tiles), a larger prefill bucket, and a bucket where the
# tile bound clips max_tiles below the bucket's tiles.
SHAPES = [(32, 32, 16), (16, 16, 16), (8, 256, 64), (4, 512, 16)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["decode", "mixed"])
@pytest.mark.parametrize("window", [1, 3])
@pytest.mark.parametrize("with_prefill_ckpt", [False, True])
def test_per_seq_metadata_matches_gather_form(shape, kind, window, with_prefill_ckpt):
    max_seqs, max_tokens, chunk = shape
    cfg = _cfg(max_tokens, chunk)
    rng = np.random.default_rng([max_seqs, max_tokens, window, with_prefill_ckpt])
    new_fn = jax.jit(lambda a: metadata.compute_per_seq_metadata(cfg, **a))
    ref_fn = jax.jit(lambda a: _reference_per_seq_metadata(cfg, **a))
    for _ in range(25):
        args = _step(rng, max_seqs, max_tokens, chunk, kind, window, with_prefill_ckpt)
        _assert_same(new_fn(args), ref_fn(args))


@pytest.mark.parametrize(
    "start_seq,end_seq", [(0, 0), (0, 32), (5, 9), (31, 32), (32, 32)]
)
def test_per_seq_metadata_at_segment_bounds(start_seq, end_seq):
    """No PER_SEQ sequence, all of them, and segments at either end."""
    cfg = _cfg(32, 16)
    rng = np.random.default_rng(start_seq)
    for _ in range(10):
        args = _step(rng, 32, 32, 16, "mixed", 2, True)
        args.update(start_seq=jnp.int32(start_seq), end_seq=jnp.int32(end_seq))
        _assert_same(
            metadata.compute_per_seq_metadata(cfg, **args),
            _reference_per_seq_metadata(cfg, **args),
        )


@pytest.mark.parametrize("n", [1, 32, 33, 96])
def test_roll_to_front_matches_jnp_roll(n):
    x = jnp.asarray(np.random.default_rng(n).integers(-1000, 1000, n), jnp.int32)
    for start in range(-2 * n - 1, 3 * n + 2):
        np.testing.assert_array_equal(
            metadata._roll_to_front(x, jnp.int32(start)), jnp.roll(x, -start)
        )


@pytest.mark.parametrize("window", [1, 2, 4])
def test_pack_metadata_matches_gather_form(window):
    rng = np.random.default_rng(window)
    for _ in range(20):
        args = _step(rng, 32, 32, 16, "mixed", window, False)
        # Offsets past the window, negative ones included, as a gather reads them.
        read_offsets = jnp.asarray(rng.integers(-2 * window, 3 * window, 32), jnp.int32)
        pack_args = dict(
            seq_lens=args["seq_lens"],
            query_start_loc=args["query_start_loc"],
            read_offsets=read_offsets,
            ckpt_indices=args["ckpt_indices"],
            end_seq=args["start_seq"],
        )
        _assert_same(
            decode.pack_metadata(**pack_args), _reference_pack_metadata(**pack_args)
        )


def test_off_by_one_roll_is_caught(monkeypatch):
    """The comparison above fails on a roll one sequence off."""
    cfg = _cfg(32, 16)
    args = _step(np.random.default_rng(3), 32, 32, 16, "mixed", 1, False)
    args.update(start_seq=jnp.int32(3), end_seq=jnp.int32(20))
    roll = metadata._roll_to_front
    monkeypatch.setattr(metadata, "_roll_to_front", lambda x, s: roll(x, s + 1))
    with pytest.raises(AssertionError):
        _assert_same(
            metadata.compute_per_seq_metadata(cfg, **args),
            _reference_per_seq_metadata(cfg, **args),
        )


def test_tile_owner_off_by_one_is_caught(monkeypatch):
    """... and on tiles mapped to the sequence one past their own."""
    cfg = _cfg(32, 16)
    args = _step(np.random.default_rng(4), 32, 32, 16, "mixed", 1, False)

    owners = metadata._tile_owners
    monkeypatch.setattr(metadata, "_tile_owners", lambda *a: owners(*a) + 1)
    with pytest.raises(AssertionError):
        _assert_same(
            metadata.compute_per_seq_metadata(cfg, **args),
            _reference_per_seq_metadata(cfg, **args),
        )
