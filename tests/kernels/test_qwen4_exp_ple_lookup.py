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


def _ngram_ids_reference(
    tokens, starts, context, multipliers, sizes, offsets, eos, per
):
    """``models.vllm.qwen4_exp.ple.ngram_ids`` with ``token_requests`` and the
    valid-token mask of ``_lookup_ids``, in Python integers."""
    count, (requests, context_len) = len(tokens), context.shape
    out = np.full((count, len(sizes)), -1, np.int64)
    for t in range(min(count, int(starts[-1]))):
        req = sum(int(t >= s) for s in starts[1:requests])
        pos = t - int(starts[req])
        mixed, crossed, per_ngram = int(tokens[t]) * multipliers[0], False, []
        for shift in range(1, context_len + 1):
            if pos >= shift:
                token = int(tokens[t - shift])
            else:
                token = int(
                    context[
                        req, min(max(context_len - shift + pos, 0), context_len - 1)
                    ]
                )
            token = eos if crossed else token
            crossed = crossed or token == eos
            mixed ^= token * multipliers[shift]
            per_ngram.append(mixed)
        for head, (size, offset) in enumerate(zip(sizes, offsets, strict=True)):
            out[t, head] = per_ngram[head // per] % size + offset
    return out


@pytest.mark.parametrize(
    "requests,token_count", [(1, 4), (16, 4), (16, 8), (3, 16), (16, 64)]
)
def test_ngram_ids_kernel_matches_int64_hash(requests, token_count):
    from vllm_torchtpu.kernels.qwen4_exp.ple import ngram_ids_kernel

    rng = np.random.default_rng(requests * 100 + token_count)
    vocab, eos, per, context_len = 248320, 248044, 8, 2
    half_bound = ((1 << 63) - 1) // vocab // 2
    multipliers = [
        2 * int(rng.integers(0, half_bound)) + 1 for _ in range(context_len + 1)
    ]
    multipliers[0] = 2 * (half_bound - 1) + 1  # the largest product
    sizes = [20_000_003 + int(rng.integers(0, 5000)) for _ in range(context_len * per)]
    offsets = [sum(sizes[:h]) for h in range(len(sizes))]
    tokens = rng.integers(0, vocab, token_count)
    tokens[rng.random(token_count) < 0.15] = eos
    context = rng.integers(0, vocab, (requests, context_len))
    context[rng.random(context.shape) < 0.2] = eos
    cuts = np.sort(rng.integers(0, token_count + 1, requests - 1))
    end = int(rng.integers(max(cuts[-1] if requests > 1 else 1, 1), token_count + 1))
    starts = np.concatenate([[0], cuts, [end]])
    if requests > 1 and token_count == 4 * requests:  # a uniform verify step
        starts = 4 * np.arange(requests + 1)
    expected = _ngram_ids_reference(
        tokens, starts, context, multipliers, sizes, offsets, eos, per
    )
    actual = jax.jit(
        lambda i, s, c: ngram_ids_kernel(
            i,
            s,
            c,
            multipliers=multipliers,
            vocab_sizes=sizes,
            offsets=offsets,
            eos_token_id=eos,
            heads_per_ngram=per,
        )
    )(
        jnp.asarray(tokens, jnp.int32),
        jnp.asarray(starts, jnp.int32),
        jnp.asarray(context, jnp.int32),
    )
    np.testing.assert_array_equal(np.asarray(actual), expected)


@pytest.mark.parametrize("token_count", [4, 16])
def test_ngram_ids_kernel_head_window_lookup(token_count):
    """The kernel's head-window first column is resident_lookup_raw's, on every
    shard (incl. past the last head), and its ids gathered with it give the
    masked gather's bytes."""
    from vllm_torchtpu.kernels.qwen4_exp.ple import head_window, ngram_ids_kernel

    rng = np.random.default_rng(token_count)
    per, eos, vocab = 4, 7, 1000
    sizes = [int(s) for s in rng.integers(13, 19, 2 * per)]
    offsets = [sum(sizes[:h]) for h in range(len(sizes))]
    head_rows = _head_rows(sizes)
    window = head_window(head_rows, LOCAL_ROWS)
    assert window is not None and window[1] < len(sizes)
    kw = dict(
        multipliers=[int(m) | 1 for m in rng.integers(1, 2**40, 3)],
        vocab_sizes=sizes,
        offsets=offsets,
        eos_token_id=eos,
        heads_per_ngram=per,
    )
    tokens = jnp.asarray(rng.integers(0, vocab, token_count), jnp.int32)
    starts = jnp.asarray(4 * np.minimum(np.arange(5), token_count // 4), jnp.int32)
    context = jnp.asarray(rng.integers(0, vocab, (4, 2)), jnp.int32)
    lookup = jax.jit(
        lambda table, ids, start, first=None: resident_lookup_raw(
            table,
            ids,
            start,
            local_rows=LOCAL_ROWS,
            head_dim=HEAD_DIM,
            chunk_tokens=8,
            head_rows=head_rows,
            first_head=first,
        )
    )
    ids = ngram_ids_kernel(tokens, starts, context, **kw)
    for start in [r * LOCAL_ROWS for r in range(5)] + [7, 61]:
        rows, table = _shard(rng)
        operand = jnp.asarray([start], jnp.int32)
        windowed, first = jax.jit(
            lambda t, s, c, v: ngram_ids_kernel(
                t, s, c, **kw, vocab_start=v, window=window
            )
        )(tokens, starts, context, operand)
        np.testing.assert_array_equal(np.asarray(windowed), np.asarray(ids))
        ends = np.asarray(window[0])
        want_first = min(int((ends <= start).sum()), len(sizes) - window[1])
        assert int(first[0]) == want_first
        got = lookup(table, ids, operand, first[0])
        np.testing.assert_array_equal(
            np.asarray(got), np.asarray(lookup(table, ids, operand))
        )
        np.testing.assert_array_equal(
            np.asarray(got), _expected(rows, np.asarray(ids), start)
        )


@pytest.fixture
def tpu_interpret(monkeypatch):
    """Pallas TPU kernels on CPU, in the TPU interpreter (DMAs, SMEM, semaphores)."""
    import functools

    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )


@pytest.mark.parametrize(
    "requests,token_count,live", [(16, 4, 1), (16, 8, 2), (16, 16, 3), (4, 16, 0)]
)
def test_head_embed_rows_matches_embedding_and_lookup(
    tpu_interpret, requests, token_count, live
):
    """``head_embed_rows`` gives the masked vocab-parallel embedding rows and the
    hashed head-window lookup's raw rows on every shard: tokens in each shard's
    org and added ranges and at their edges, EOS resets, idle requests (no rows
    from ``starts[-1]`` on), owned and unowned ids of every window column."""
    from vllm_torchtpu.kernels.qwen4_exp.ple import head_embed_rows, head_window

    rng = np.random.default_rng(requests * 100 + token_count + live)
    shards, per, context_len, eos = 4, 8, 2, 7
    org, padding, added, hidden = 60, 4, 4, 256
    vocab = org + padding + added  # one shard's embedding rows
    sizes = [int(s) for s in rng.integers(13, 19, context_len * per)]
    offsets = [sum(sizes[:h]) for h in range(len(sizes))]
    head_rows = _head_rows(sizes)
    local_rows = -(-sum(sizes) // shards // 16) * 16  # whole 128-byte segments
    window = head_window(head_rows, local_rows)
    assert window is not None
    kw = dict(
        multipliers=[int(m) | 1 for m in rng.integers(1, 2**40, context_len + 1)],
        vocab_sizes=sizes,
        offsets=offsets,
        eos_token_id=eos,
        heads_per_ngram=per,
    )
    call = jax.jit(
        lambda *args: head_embed_rows(
            *args, **kw, local_rows=local_rows, head_dim=HEAD_DIM, window=window
        )
    )
    added_start = shards * org
    for shard in range(shards):
        org_start = shard * org
        tokens = rng.integers(0, shards * org + added, token_count)
        edges = [max(org_start - 1, 0), org_start, org_start + org - 1, org_start + org]
        tokens[:4] = rng.permutation(edges + [added_start, added_start + added - 1])[:4]
        tokens[rng.random(token_count) < 0.15] = eos
        starts = np.minimum(4 * np.arange(requests + 1), 4 * live)
        context = rng.integers(0, vocab, (requests, context_len))
        context[rng.random(context.shape) < 0.2] = eos
        rows = rng.integers(-128, 128, (local_rows, HEAD_DIM), dtype=np.int8)
        table = rows.view(np.uint8).reshape(-1, 128)
        embedding = rng.standard_normal((vocab, hidden)).astype(np.float32)
        bounds = [
            shard * local_rows,
            org_start,
            org_start + org,
            padding,
            added_start,
            added_start + added,
        ]
        part, raw = call(
            jnp.asarray(table),
            jnp.asarray(embedding, jnp.bfloat16),
            jnp.asarray(tokens, jnp.int32),
            jnp.asarray(starts, jnp.int32),
            jnp.asarray(context.T, jnp.int32),
            [jnp.asarray(b, jnp.int32) for b in bounds],
        )
        in_org = (tokens >= org_start) & (tokens < org_start + org)
        in_added = (tokens >= added_start) & (tokens < added_start + added)
        local = np.where(
            in_org, tokens - org_start, tokens - added_start + org + padding
        )
        want_part = np.where(
            (in_org | in_added)[:, None],
            embedding.astype(jnp.bfloat16)[np.where(in_org | in_added, local, 0)],
            0,
        )
        np.testing.assert_array_equal(
            np.asarray(part).view(np.uint16),
            want_part.astype(jnp.bfloat16).view(np.uint16),
        )
        ids = _ngram_ids_reference(
            tokens, starts, context, kw["multipliers"], sizes, offsets, eos, per
        )
        np.testing.assert_array_equal(
            np.asarray(raw), _expected_rows(rows, ids, shard * local_rows, local_rows)
        )


def _expected_rows(rows, ids, start, local_rows):
    local = ids - start
    owned = (local >= 0) & (local < local_rows)
    out = np.where(owned[..., None], rows[np.where(owned, local, 0)], 0)
    return out.reshape(ids.shape[0], -1).astype(np.int8)
