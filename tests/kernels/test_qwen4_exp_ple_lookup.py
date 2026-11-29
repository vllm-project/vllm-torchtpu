# SPDX-License-Identifier: Apache-2.0
"""The PLE raw lookup takes its shard's first row as an operand, so one
compiled program serves every TP rank (TPU_PRECOMPILE_PEER_REPLAY)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.qwen4_exp.ple import owned_head_span, resident_lookup_raw

HEAD_DIM = 160
LOCAL_ROWS = 32  # rows * HEAD_DIM fills whole 128-element segments


def _shard(rng):
    rows = rng.integers(-128, 128, (LOCAL_ROWS, HEAD_DIM), dtype=np.int8)
    return rows, jnp.asarray(rows.reshape(-1, 128))


def _expected(rows, ids, start):
    local = ids - start
    owned = (local >= 0) & (local < LOCAL_ROWS)
    out = np.where(owned[..., None], rows[np.where(owned, local, 0)], 0)
    return out.reshape(ids.shape[0], -1).astype(np.int8)


@pytest.mark.parametrize("token_count", [1, 5, 8, 13])
def test_operand_start_matches_constant_start(token_count):
    rng = np.random.default_rng(token_count)
    rows, table = _shard(rng)
    start = 3 * LOCAL_ROWS
    ids = rng.integers(start - 8, start + LOCAL_ROWS + 8, (token_count, 2))
    ids[0, 0] = -1
    constant = resident_lookup_raw(
        table, jnp.asarray(ids), start, local_rows=LOCAL_ROWS, head_dim=HEAD_DIM
    )
    operand = resident_lookup_raw(
        table,
        jnp.asarray(ids),
        jnp.asarray([start], jnp.int32),
        local_rows=LOCAL_ROWS,
        head_dim=HEAD_DIM,
    )
    np.testing.assert_array_equal(np.asarray(operand), np.asarray(constant))
    np.testing.assert_array_equal(np.asarray(operand), _expected(rows, ids, start))


def test_one_program_serves_every_shard():
    rng = np.random.default_rng(0)
    lookup = jax.jit(
        lambda table, ids, start: resident_lookup_raw(
            table, ids, start, local_rows=LOCAL_ROWS, head_dim=HEAD_DIM
        )
    )
    ids = rng.integers(0, 4 * LOCAL_ROWS, (8, 2))
    for rank in range(4):
        rows, table = _shard(rng)
        start = rank * LOCAL_ROWS
        got = lookup(table, jnp.asarray(ids), jnp.asarray([start], jnp.int32))
        np.testing.assert_array_equal(np.asarray(got), _expected(rows, ids, start))
    assert lookup._cache_size() == 1


@pytest.mark.parametrize("chunk_tokens", [16, 64, 256])
@pytest.mark.parametrize("token_count", [1, 13, 64, 300])
def test_larger_chunks_match_eight_token_chunks(chunk_tokens, token_count):
    """VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS changes only how many tokens one
    gather takes, including steps shorter than a chunk and ragged tails."""
    rng = np.random.default_rng(chunk_tokens + token_count)
    rows, table = _shard(rng)
    start = jnp.asarray([LOCAL_ROWS], jnp.int32)
    ids = rng.integers(0, 3 * LOCAL_ROWS, (token_count, 2))
    want = resident_lookup_raw(
        table, jnp.asarray(ids), start, local_rows=LOCAL_ROWS, head_dim=HEAD_DIM
    )
    got = resident_lookup_raw(
        table,
        jnp.asarray(ids),
        start,
        local_rows=LOCAL_ROWS,
        head_dim=HEAD_DIM,
        chunk_tokens=chunk_tokens,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(got), _expected(rows, ids, LOCAL_ROWS))


@pytest.mark.parametrize("owned_pct", [13, 25, 50, 100])
@pytest.mark.parametrize("chunk_tokens", [8, 64, 256])
@pytest.mark.parametrize("token_count", [1, 13, 64, 300])
def test_owned_gather_matches_masked_gather(owned_pct, chunk_tokens, token_count):
    """VLLM_TPU_PLE_OWNED_GATHER_PCT gathers only this shard's ids and is
    bit-identical, including chunks that own more than the buffer (they take
    the masked gather) and -1 padding ids."""
    rng = np.random.default_rng(owned_pct * 1000 + chunk_tokens + token_count)
    rows, table = _shard(rng)
    start = jnp.asarray([2 * LOCAL_ROWS], jnp.int32)
    # 8 shards' worth of vocab: about 1/8 of the ids are this shard's.
    ids = rng.integers(0, 8 * LOCAL_ROWS, (token_count, 3))
    ids[0, 0] = -1
    want = resident_lookup_raw(
        table,
        jnp.asarray(ids),
        start,
        local_rows=LOCAL_ROWS,
        head_dim=HEAD_DIM,
        chunk_tokens=chunk_tokens,
    )
    got = resident_lookup_raw(
        table,
        jnp.asarray(ids),
        start,
        local_rows=LOCAL_ROWS,
        head_dim=HEAD_DIM,
        chunk_tokens=chunk_tokens,
        owned_pct=owned_pct,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(got), _expected(rows, ids, 2 * LOCAL_ROWS))


def test_owned_gather_overflow_takes_masked_path():
    """A chunk whose ids are all this shard's overflows a 13% buffer."""
    rng = np.random.default_rng(7)
    rows, table = _shard(rng)
    ids = rng.integers(0, LOCAL_ROWS, (64, 3))  # every id owned by shard 0
    got = resident_lookup_raw(
        table,
        jnp.asarray(ids),
        jnp.asarray([0], jnp.int32),
        local_rows=LOCAL_ROWS,
        head_dim=HEAD_DIM,
        chunk_tokens=64,
        owned_pct=13,
    )
    np.testing.assert_array_equal(np.asarray(got), _expected(rows, ids, 0))


def _head_rows(sizes):
    ends = np.cumsum(sizes)
    return tuple((int(e - n), int(e)) for e, n in zip(ends, sizes))


def test_owned_head_span():
    rows = _head_rows([10, 10, 10, 10])
    assert owned_head_span(rows, 40) == 4
    assert owned_head_span(rows, 20) == 3  # starting at row 9: heads 0-2
    assert owned_head_span(rows, 11) == 2
    assert owned_head_span(rows, 1) == 1
    assert owned_head_span(_head_rows([10, 3, 10]), 5) == 3
    with pytest.raises(ValueError, match="ascend"):
        owned_head_span(((0, 10), (5, 20)), 4)


@pytest.mark.parametrize("owned_pct", [0, 20])
@pytest.mark.parametrize("chunk_tokens", [8, 64])
@pytest.mark.parametrize("token_count", [1, 5, 8, 13, 64, 300])
def test_head_window_matches_masked_gather(owned_pct, chunk_tokens, token_count):
    """With each id column inside its head's row range (or -1), gathering only
    the shard's head window gives the masked gather's bytes on every shard,
    including one past the last head (padding rows)."""
    rng = np.random.default_rng(owned_pct + chunk_tokens + token_count)
    sizes = rng.integers(13, 19, 8)  # 4-ish shards of LOCAL_ROWS rows
    head_rows = _head_rows(sizes)
    assert owned_head_span(head_rows, LOCAL_ROWS) < len(sizes)
    ids = np.stack(
        [rng.integers(first, end, token_count) for first, end in head_rows], axis=1
    )
    ids[rng.random(ids.shape) < 0.1] = -1
    lookup = jax.jit(
        lambda table, ids, start, head_rows=None: resident_lookup_raw(
            table,
            ids,
            start,
            local_rows=LOCAL_ROWS,
            head_dim=HEAD_DIM,
            chunk_tokens=chunk_tokens,
            owned_pct=owned_pct,
            head_rows=head_rows,
        ),
        static_argnames="head_rows",
    )
    for start in [r * LOCAL_ROWS for r in range(5)] + [7, 61]:
        rows, table = _shard(rng)
        operand = jnp.asarray([start], jnp.int32)
        want = lookup(table, jnp.asarray(ids), operand)
        got = lookup(table, jnp.asarray(ids), operand, head_rows=head_rows)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        np.testing.assert_array_equal(np.asarray(got), _expected(rows, ids, start))
