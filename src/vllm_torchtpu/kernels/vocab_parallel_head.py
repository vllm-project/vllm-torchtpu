# SPDX-License-Identifier: Apache-2.0
"""LM heads with the vocabulary sharded over the DP ranks of an EP mesh.

Under DP attention every rank streams the whole [vocab, hidden] head for its
own few rows. Here each rank holds one ``shard``-row slice of the head, the
ranks' rows are exchanged first, and each rank multiplies every rank's rows by
its slice, so a step streams the head once across the mesh instead of once per
rank. The functions run inside ``shard_map`` over ``AXIS``; every rank passes
equal shapes.

- ``target_logits``: the logits come back to their rows' rank by an all-to-all,
  so each rank ends with full-vocabulary logits for its own rows, the values
  the replicated head gives (each logit is the same full-K dot).
- ``target_samples``: no logits come back. Each rank reduces its slice to
  per-row records in the head kernel (the slice's argmax, and its Gumbel-max
  winner at the row's temperature), one small all-to-all returns every
  slice's records to the row's rank, and the best record over slices is the
  full-vocabulary token. The argmax is the replicated head's; a sampled token
  follows the distribution of sampling the full row, from other draws.
- ``dspark_samples``: the DSpark draft head plus its greedy Markov chain. Each
  rank runs the replicated sampler's Markov kernel on its vocabulary slice of
  the base logits and Markov head; each slot's per-tile winners are reduced
  over ranks with the kernel's own rule (NaN first, then the largest BF16
  score, then the lowest token id), so the tokens equal the replicated
  sampler's. With per-request temperatures the slots are sampled instead:
  each slice reports its Gumbel-max winner and the same reduction picks the
  draw over the full vocabulary.

Rows are exchanged as all-to-alls of copies rather than all-gathers, as the
Engram HBM lookup does (`deepseek_v41/common/engram_hbm.py`), to stay off the
SparseCore all-gather offload that serving configures.
"""

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.logits_head import (
    SLICE_TILE,
    logits_head_slice,
    logits_head_slice_records,
)
from vllm_torchtpu.kernels.markov_sampling import (
    chain_supported,
    markov_chain,
    reduce_candidates,
    slot_candidates,
)

# Single character: torch_tpu's local-shape helper iterates a spec entry.
AXIS = "d"


def shard_rows(vocab_size: int, world: int) -> int:
    """Rows of each rank's head slice: the vocabulary split ``world`` ways,
    rounded up to whole ``SLICE_TILE`` tiles (the last slices are padded)."""
    per_rank = -(-vocab_size // world)
    return -(-per_rank // SLICE_TILE) * SLICE_TILE


def markov_rows(shard: int) -> int:
    """Rows of each rank's Markov head slice: the head slice rounded up to the
    Markov kernel's 512-column chunks, so one kernel tile covers it."""
    return -(-shard // 512) * 512


def _gather_rows(x: jax.Array, world: int) -> jax.Array:
    """[n, ...] on every rank -> [world, n, ...], rank-ordered, on every rank."""
    copies = jnp.broadcast_to(x[None], (world, *x.shape))
    return jax.lax.all_to_all(copies, AXIS, 0, 0, tiled=True)


FP8 = jnp.float8_e4m3fn
# Bytes after an FP8 row in the row exchange: its scale, then int32 params.
_ROW_TAIL = 128


def quantize_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """[n, K] -> FP8 rows and their [n, 1] float32 scales (row max |x| over
    the FP8 maximum; 1 for a zero row)."""
    x = x.astype(jnp.float32)
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True) / float(jnp.finfo(FP8).max)
    scale = jnp.where(scale == 0.0, 1.0, scale)
    return (x / scale).astype(FP8), scale


def _pack_fp8_rows(x: jax.Array, params: jax.Array | None = None) -> jax.Array:
    """[n, K] rows (and [n, p] int32 params) -> [n, K + _ROW_TAIL] uint8: the
    FP8 row, its scale and the params, exchanged as one row."""
    rows, width = x.shape
    q, scale = quantize_rows(x)
    words = jax.lax.bitcast_convert_type(scale, jnp.int32)
    if params is not None:
        words = jnp.concatenate([words, params], axis=1)
    tail = jax.lax.bitcast_convert_type(words, jnp.uint8).reshape(rows, -1)
    assert tail.shape[1] <= _ROW_TAIL
    tail = jnp.pad(tail, ((0, 0), (0, _ROW_TAIL - tail.shape[1])))
    return jnp.concatenate([jax.lax.bitcast_convert_type(q, jnp.uint8), tail], 1)


def _unpack_fp8_rows(
    packed: jax.Array, width: int, num_params: int = 0
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_pack_fp8_rows`' [N, K + _ROW_TAIL] rows -> FP8 [N, K], their [N, 1]
    scales and [N, num_params] int32 params."""
    rows = packed.shape[0]
    q = jax.lax.bitcast_convert_type(packed[:, :width], FP8)
    tail = packed[:, width : width + 4 * (1 + num_params)].reshape(rows, -1, 4)
    words = jax.lax.bitcast_convert_type(tail, jnp.int32)
    scale = jax.lax.bitcast_convert_type(words[:, :1], jnp.float32)
    return q, scale, words[:, 1:]


def _exchange_rows(
    hidden: jax.Array,
    params: jax.Array | None,
    world: int,
    weight_scale: jax.Array | None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None, jax.Array | None]:
    """Every rank's [n, K] rows (and [n, p] int32 params), rank-major:
    ([world * n, K] rows, the head kernel's scales or None, [world * n, p]
    params or None). BF16 rows, or FP8 rows when the slice is FP8
    (``weight_scale``) with their scales; params ride in the same exchange."""
    rows, width = hidden.shape
    if weight_scale is None and params is None:
        return _gather_rows(hidden, world).reshape(world * rows, width), None, None
    if weight_scale is None:
        # The params ride in a tail of the row (as 16-bit words), as with FP8.
        words = jax.lax.bitcast_convert_type(params, jnp.uint16).reshape(rows, -1)
        tail = jnp.pad(words, ((0, 0), (0, _ROW_TAIL // 2 - words.shape[1])))
        row = jax.lax.bitcast_convert_type(hidden, jnp.uint16)
        every = _gather_rows(jnp.concatenate([row, tail], 1), world)
        every = every.reshape(world * rows, -1)
        every_param = every[:, width : width + words.shape[1]]
        every_param = every_param.reshape(world * rows, params.shape[1], 2)
        return (
            jax.lax.bitcast_convert_type(every[:, :width], jnp.bfloat16),
            None,
            jax.lax.bitcast_convert_type(every_param, jnp.int32),
        )
    packed = _gather_rows(_pack_fp8_rows(hidden, params), world)
    num_params = 0 if params is None else params.shape[1]
    q, scale, every_param = _unpack_fp8_rows(
        packed.reshape(world * rows, -1), width, num_params
    )
    return q, (scale, weight_scale), every_param if num_params else None


def target_logits(
    hidden: jax.Array,
    weight_shard: jax.Array,
    *,
    world: int,
    vocab_size: int,
    chunks: int = 1,
    weight_scale: jax.Array | None = None,
) -> jax.Array:
    """[R, K] rows and this rank's [S, K] head slice -> [R, vocab] logits.

    ``chunks`` splits the slice's tiles so each chunk's exchange can overlap
    the next chunk's matmul. With ``weight_scale`` ([1, S] float32) the slice
    is FP8, and the rows are exchanged and multiplied in FP8."""
    rows, width = hidden.shape
    shard = weight_shard.shape[0]
    tiles = shard // SLICE_TILE
    every_row, scales, _ = _exchange_rows(hidden, None, world, weight_scale)
    parts = []
    start = 0
    for c in range(chunks):
        count = (tiles - start) // (chunks - c)
        part = logits_head_slice(
            every_row, weight_shard, tile_start=start, num_tiles=count, scales=scales
        ).reshape(world, rows, count * SLICE_TILE)
        # [destination rank, R, cols] -> [source slice, R, cols]
        parts.append(jax.lax.all_to_all(part, AXIS, 0, 0, tiled=True))
        start += count
    logits = parts[0] if chunks == 1 else jnp.concatenate(parts, axis=2)
    logits = jnp.transpose(logits, (1, 0, 2)).reshape(rows, world * shard)
    return logits[:, :vocab_size]


def target_samples(
    hidden: jax.Array,
    weight_shard: jax.Array,
    temperature: jax.Array,
    excluded: jax.Array,
    state: jax.Array,
    rank: jax.Array,
    *,
    world: int,
    vocab_size: int,
    weight_scale: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """[R, K] rows and this rank's [S, K] head slice -> [R] int32 token ids
    over the full vocabulary, and the next ``state``.

    Served only on FP8 slices (`TPUModelRunner._samples_on_slices`): on BF16
    slices it halted the SparseCores minutes into served runs, which offline
    calls never reproduced; the BF16 form stays for tests.

    temperature: [R] float32, the row's sampling temperature; a row at 0
        takes its argmax;
    excluded: [R] int32, a token the row may not sample (-1 for none);
    state: [1, 2] int32 (key, counter) of this rank's draws: keys differ
        across ranks, and the counter advances once per call;
    rank: [1, 1] this rank's mesh index (an input: torch_tpu's SPMD lowering
        rejects reading the partition id in the program);
    weight_scale: as `target_logits`'.
    """
    rows = hidden.shape[0]
    shard = weight_shard.shape[0]
    start = rank[0, 0] * shard
    every_row, scales, params = _exchange_rows(
        hidden,
        jnp.stack(
            [jax.lax.bitcast_convert_type(temperature, jnp.int32), excluded], axis=1
        ),
        world,
        weight_scale,
    )
    divisor = jax.lax.bitcast_convert_type(params[:, :1], jnp.float32)
    records = logits_head_slice_records(
        every_row,
        weight_shard,
        jnp.where(divisor == 0.0, 1.0, divisor),  # greedy rows: any divisor
        params[:, 1:] - start,
        state[0, 0] ^ state[0, 1],
        start,
        vocab_size=vocab_size,
        scales=scales,
    )
    # [destination rank, R, 4] -> [source slice, R, 4]
    every = jax.lax.all_to_all(
        records[:, :4].reshape(world, rows, 4), AXIS, 0, 0, tiled=True
    )
    best, drawn = (
        reduce_candidates(
            jax.lax.bitcast_convert_type(every[:, :, 2 * k], jnp.float32),
            every[:, :, 2 * k + 1],
        )
        for k in range(2)
    )
    return jnp.where(temperature == 0.0, best, drawn), state.at[0, 1].add(1)


def dspark_samples(
    hidden: jax.Array,
    anchors: jax.Array,
    markov_embed: jax.Array,
    markov_shard: jax.Array,
    weight_shard: jax.Array,
    rank: jax.Array,
    *,
    world: int,
    vocab_size: int,
    weight_scale: jax.Array | None = None,
    temperature: jax.Array | None = None,
    seed: jax.Array | None = None,
) -> jax.Array:
    """Greedy, or with ``temperature`` sampled, DSpark block tokens for this
    rank's requests.

    hidden: [slots * n, K] normed head inputs, slot-major (slot s holds rows
        s*n .. s*n+n-1), n requests per slot (zero-padded);
    anchors: [n] token ids seeding the Markov chain;
    markov_embed: the full [vocab, r] Markov embedding;
    markov_shard / weight_shard: this rank's [markov_rows(S), r] Markov head
        and [S, K] LM head slices (vocabulary rows from rank*S; zero rows past
        S or the vocabulary);
    rank: [1, 1] this rank's mesh index;
    weight_scale: as `target_logits`';
    temperature: [n] float32, each request's sampling temperature: its slots
        are drawn from softmax(scores / temperature) by Gumbel-max on every
        slice (`slot_candidates`), the winner over slices being the draw over
        the full vocabulary; a request at 0 takes the greedy token (up to the
        greedy kernel's NaN order);
    seed: int32 scalar of this call's draws, different on every rank so the
        slices draw independently (with ``temperature``).
    Returns [n, slots] int32 token ids.
    """
    n = anchors.shape[0]
    slots = hidden.shape[0] // n
    shard = weight_shard.shape[0]

    def slot_major(x):  # [rank, slot, n, ...] -> [slot, rank, n, ...]
        x = jnp.transpose(x.reshape(world, slots, n, -1), (1, 0, 2, 3))
        return x.reshape(slots * world * n, -1)

    params = anchors.astype(jnp.int32)[:, None]
    if temperature is not None:
        # The rows' temperatures ride with their anchors.
        params = jnp.concatenate(
            [params, jax.lax.bitcast_convert_type(temperature, jnp.int32)[:, None]],
            axis=1,
        )
    if weight_scale is None:
        every_row, scales, _ = _exchange_rows(hidden, None, world, None)
        every_param = _gather_rows(params, world).reshape(world * n, -1)
    else:
        # FP8 rows carry a 128-byte tail anyway: each request's params ride
        # in its rows' tails, with no exchange of their own.
        every_row, scales, every_param = _exchange_rows(
            hidden, jnp.tile(params, (slots, 1)), world, weight_scale
        )
        # Rank-major [world, slots, n, p]: slot 0's copy of each request's.
        every_param = every_param.reshape(world, slots, n, -1)[:, 0]
        every_param = every_param.reshape(world * n, -1)
    every_row = slot_major(every_row)
    if scales is not None:
        scales = (slot_major(scales[0]), scales[1])
    base = logits_head_slice(
        every_row, weight_shard, num_tiles=shard // SLICE_TILE, scales=scales
    )
    me = rank[0, 0]
    prev = every_param[:, 0]
    every_temperature = None
    if temperature is not None:
        every_temperature = jax.lax.bitcast_convert_type(
            every_param[:, 1:], jnp.float32
        )
    if temperature is None and chain_supported(world * n):
        # One kernel for the greedy chain; columns past the vocabulary or the slice
        # are not candidates (the widened -inf columns below never win).
        every = markov_chain(
            prev,
            base,
            markov_embed,
            markov_shard,
            me,
            jnp.clip(vocab_size - me * shard, 0, shard),
            ep=world,
            slots=slots,
            min_limit=max(0, min(shard, vocab_size - (world - 1) * shard)),
        )
        return jax.lax.dynamic_slice_in_dim(every, me * n, n, axis=0)
    # Widened to the Markov slice; columns past the vocabulary score -inf, and
    # a real token at -inf still wins their tie, being lower.
    cols = markov_shard.shape[0]
    col = jnp.arange(cols, dtype=jnp.int32)
    valid = (col < shard) & (me * shard + col < vocab_size)
    base = jnp.pad(base, ((0, 0), (0, cols - shard)))
    base = jnp.where(valid[None, :], base, -jnp.inf).astype(base.dtype)
    no_index = jnp.iinfo(jnp.int32).max
    tokens = []
    for slot in range(slots):
        # The replicated sampler's kernel on this slice: the same per-token
        # BF16 scores.
        value, index = slot_candidates(
            markov_embed[prev],
            markov_shard,
            base,
            slot=slot,
            group=cols,
            temperature=every_temperature,
            seed=seed,
        )
        index = jnp.where(index == no_index, no_index, index + me * shard)
        both = jnp.stack([jax.lax.bitcast_convert_type(value, jnp.int32), index])
        every = _gather_rows(both, world)  # [world, 2, tiles, W*n]
        prev = reduce_candidates(
            jax.lax.bitcast_convert_type(every[:, 0], jnp.float32).reshape(
                -1, world * n
            ),
            every[:, 1].reshape(-1, world * n),
        )
        tokens.append(prev)
    every = jnp.stack(tokens, axis=1)  # [W*n, slots]
    return jax.lax.dynamic_slice_in_dim(every, me * n, n, axis=0)
