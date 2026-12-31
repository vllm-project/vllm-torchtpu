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
"""Hy4-Flash Engram hashing in a TensorCore kernel.

The Engram hash of the n-gram of order `o + 2` ending at a token XORs a term
per position, `token_map[id] * multiplier[k]` (int64, wrapping) for the id
`k` positions back (`EngramHasher.token_terms`, `older_terms`); a missing
position blocks itself and the older ones, which take the pad id's terms.
Each head takes its order's hash modulo its prime. `engram_hash` gives every
Engram layer's rows for a chunk in one kernel:

- `pack_term_table` puts every term of an id in one `[V + 1, 128]` int32
  row: position `k`'s term of layer `l` in lanes `2 (k L + l)` (low word)
  and `2 (k L + l) + 1` (high word), then a live flag (0 for the pad id) and
  a valid flag. Row `V` is zero: ids outside the vocabulary read it.
- The scalar core copies each token's row into VMEM by DMA, as
  `vocab_embedding` does, and waits for them all at once (a DMA wait counts
  bytes). An id at `p-k` inside the chunk is token `t - k`'s, whose row is
  already there; only the ids before each chunk (the staged lookbacks,
  `EngramStaging`), `orders (orders + 1) / 2` a request, take DMAs of their
  own, issued per request.
- Transposed, tokens on lanes, the rows of `p-k` are the own rows rolled by
  `k` lanes, or the lookback ones; a missing id blocks the older positions,
  which take the pad id's terms. They XOR into each order's hash words. The
  64-bit hash modulo a head's prime (about 2^23 in the checkpoint) is exact
  in 32-bit lanes: Horner's rule a byte at a time, each step's quotient from
  an f32 reciprocal, then corrected by one prime.

`engram_carry` is the runner hook's step under async scheduling with
speculative decoding: it puts on the device the ids before each chunk that
the host cannot know yet (`hooks.VerifyWindows`).
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

LANES = 128
# The kernel's token axis is padded to whole transposed tiles.
BLOCK = 128
# A head's prime: `(r << 8) | byte` must fit 32 bits for `r` below it, and
# above the low bound an f32 quotient is off by at most one.
MIN_PRIME = 1 << 10
MAX_PRIME = 1 << 24
# Fields of a request in `EngramStaging`'s carry words.
CARRY_FIELDS = 4


@dataclasses.dataclass(frozen=True)
class EngramStaging:
    """The int32 words the runner hook stages for `engram_hash`, in one flat
    buffer:

    - `[orders + 1, max_tokens]` from 0: row `k - 1` the source of each
      token's id at `p-k` (an index into the chunk's input ids, then into
      the lookbacks; `-1` for none), row `orders` 1 for a real token.
    - `[max_reqs, orders]` from `lookback`: each request's ids before its
      chunk, the latest first (`-1` before the sequence start).
    - `[2, max_reqs]` from `requests`: each request's first token in the
      chunk and its tokens; then the chunk's number of requests.
    - `[CARRY_FIELDS, max_reqs]` from `carry`: for `engram_carry`, whether a
      request's lookback comes from its last window, that window's row, its
      rejected count's index and its drafts.
    """

    max_tokens: int
    max_reqs: int
    orders: int

    @property
    def lookback(self) -> int:
        return self.max_tokens * (self.orders + 1)

    @property
    def requests(self) -> int:
        return self.lookback + self.max_reqs * self.orders

    @property
    def num_reqs(self) -> int:
        return self.requests + 2 * self.max_reqs

    @property
    def carry(self) -> int:
        return self.num_reqs + 1

    @property
    def size(self) -> int:
        return self.carry + CARRY_FIELDS * self.max_reqs


def pack_term_table(terms: np.ndarray, pad_id: int) -> np.ndarray:
    """`[V + 1, 128]` int32 rows of `terms` (`[orders + 1, layers, V]` int64,
    position `k` first); see the module docstring."""
    positions, layers, vocab = terms.shape
    words = 2 * positions * layers
    if words + 2 > LANES:
        raise ValueError(f"{positions} x {layers} terms do not fit a row")
    table = np.zeros((vocab + 1, LANES), np.int32)
    pairs = np.ascontiguousarray(terms.transpose(2, 0, 1)).view("<i4")
    table[:vocab, :words] = pairs.reshape(vocab, words)
    table[:vocab, words : words + 2] = 1
    table[pad_id, words] = 0
    return table


def head_params(primes: list[int], orders: list[int]) -> np.ndarray:
    """`[C', 128]` int32 for `engram_hash`'s `heads`: per column (local head)
    its prime, its order index and `2^64` modulo its prime, `C'` the columns
    and a live row rounded up to 8. Padding columns take `MIN_PRIME`."""
    for prime in primes:
        if not MIN_PRIME <= prime < MAX_PRIME:
            raise ValueError(f"Engram prime {prime} is outside [2^10, 2^24)")
    rows = -(-(len(primes) + 1) // 8) * 8
    params = np.zeros((rows, LANES), np.int32)
    params[:, 0] = MIN_PRIME
    params[: len(primes), 0] = primes
    params[: len(primes), 1] = orders
    params[:, 2] = [(1 << 64) % int(p) for p in params[:, 0]]
    return params


def _mod_u64(hi: jax.Array, lo: jax.Array, prime: jax.Array) -> jax.Array:
    """`hi:lo` (an unsigned 64-bit value) modulo `prime` (broadcast), each
    in `[MIN_PRIME, MAX_PRIME)`.

    Each step takes `v = (r << 8) | byte < 2^32` modulo the prime: an f32
    estimate `q` of `v / prime` is within one of `floor(v / prime)`, so the
    32-bit wrapping `v - q * prime` is the true remainder up to one prime.
    """
    inv = 1.0 / prime.astype(jnp.float32)
    r = jnp.zeros_like(lo)
    for word in (hi, lo):
        for shift in (24, 16, 8, 0):
            byte = lax.shift_right_logical(word, jnp.int32(shift)) & 0xFF
            v = (r << 8) | byte
            unsigned = v.astype(jnp.float32) + jnp.where(v < 0, 2.0**32, 0.0)
            q = jnp.floor(unsigned * inv).astype(jnp.int32)
            r = v - q * prime
            r = jnp.where(r < 0, r + prime, r)
            r = jnp.where(r >= prime, r - prime, r)
    return r


def _mod_i64(
    hi: jax.Array, lo: jax.Array, prime: jax.Array, wrap: jax.Array
) -> jax.Array:
    """`hi:lo` (a signed 64-bit value) modulo `prime`, in `[0, prime)`;
    `wrap` is `2^64 mod prime`."""
    r = _mod_u64(hi, lo, prime)
    # A negative int64 is its unsigned value less 2^64.
    r = r - jnp.where(hi < 0, wrap, 0)
    return jnp.where(r < 0, r + prime, r)


def _hash_kernel(
    staged,
    ids,
    tokens_ref,
    table_hbm,
    heads_ref,
    out_ref,
    own,
    back,
    sems,
    *,
    layout: EngramStaging,
    num_tokens: int,
    columns: tuple[int, ...],
    layers: int,
    pad_row: int,
):
    orders = layout.orders
    reqs = layout.max_reqs
    vocab = table_hbm.shape[0] - 1
    words = 2 * layers
    live_word = (orders + 1) * words
    valid_word = live_word + 1
    padded = out_ref.shape[1]

    def copy(dst, row, sem):
        return pltpu.make_async_copy(table_hbm.at[pl.ds(row, 1)], dst, sem)

    def issue(t, carry):
        own_id = ids[t]
        valid = (own_id >= 0) & (own_id < vocab)
        copy(own.at[pl.ds(t, 1)], jnp.where(valid, own_id, vocab), sems.at[0]).start()
        return carry

    lax.fori_loop(0, num_tokens, issue, 0, unroll=8)
    # The pad id's row, after the tokens'.
    copy(own.at[pl.ds(padded, 1)], pad_row, sems.at[0]).start()

    # The ids before each request's chunk: its token `j`'s at `p-k`, `k > j`;
    # a chunk shorter than `j + 1` tokens writes a spare row.
    pairs = [(j, k) for j in range(orders) for k in range(j + 1, orders + 1)]
    num_reqs = jnp.clip(staged[layout.num_reqs], 0, reqs)

    def before(r, carry):
        first = staged[layout.requests + r]
        count = staged[layout.requests + reqs + r]
        for j, k in pairs:
            older = staged[layout.lookback + r * orders + (k - j - 1)]
            ok = (older >= 0) & (older < vocab)
            dst = jnp.where(j < count, first + j, padded)
            copy(
                back.at[k - 1, pl.ds(dst, 1)], jnp.where(ok, older, vocab), sems.at[1]
            ).start()
        return carry

    lax.fori_loop(0, num_reqs, before, 0)

    # A DMA wait counts bytes: one for the tokens' and pad rows.
    pltpu.make_async_copy(
        table_hbm.at[pl.ds(0, num_tokens + 1)],
        own.at[pl.ds(0, num_tokens + 1)],
        sems.at[0],
    ).wait()

    def wait(i, carry):
        copy(back.at[0, pl.ds(0, 1)], 0, sems.at[1]).wait()
        return carry

    lax.fori_loop(0, num_reqs * len(pairs), wait, 0)

    # Tokens on lanes from here.
    rows = own[:padded].T  # [128 words, T']
    pad_words = own[padded : padded + 8].T[:, 0:1]  # [128, 1]
    shape = (1, rows.shape[1])
    token = lax.broadcasted_iota(jnp.int32, shape, 1)
    acc = rows[:words]
    blocked = None
    hashes = []
    for k in range(1, orders + 1):
        lo, hi = k * words, (k + 1) * words
        src = tokens_ref[k - 1 : k, :]
        inside = (src >= 0) & (src == token - k)
        befores = back[k - 1, :padded].T
        cand = jnp.where(inside, pltpu.roll(rows[lo:hi], k, 1), befores[lo:hi])
        valid = jnp.where(
            inside,
            pltpu.roll(rows[valid_word : valid_word + 1], k, 1),
            befores[valid_word : valid_word + 1],
        )
        missing = (src < 0) | (valid == 0)
        blocked = missing if blocked is None else blocked | missing
        acc = acc ^ jnp.where(blocked, pad_words[lo:hi], cand)
        hashes.append(acc)
    live = (tokens_ref[orders : orders + 1, :] != 0) & (
        rows[live_word : live_word + 1] != 0
    )

    params = heads_ref[...]
    shape = out_ref.shape
    prime = jnp.broadcast_to(params[:, 0:1], shape)
    order = jnp.broadcast_to(params[:, 1:2], shape)
    wrap = jnp.broadcast_to(params[:, 2:3], shape)
    column = lax.broadcasted_iota(jnp.int32, shape, 0)

    def pick(word):
        """`[C', T']`: each column's hash word (`word` 0 low, 1 high) of its
        layer and order."""
        out = jnp.zeros(shape, jnp.int32)
        for c, layer in enumerate(columns):
            for o, h in enumerate(hashes):
                at = 2 * layer + word
                value = jnp.broadcast_to(h[at : at + 1], shape)
                out = jnp.where((column == c) & (order == o), value, out)
        return out

    r = _mod_i64(pick(1), pick(0), prime, wrap)
    live_rows = jnp.broadcast_to(live.astype(jnp.int32), shape)
    num_columns = len(columns)
    out_ref[...] = jnp.where(
        column < num_columns, r, jnp.where(column == num_columns, live_rows, 0)
    )


@functools.partial(jax.jit, static_argnames=("layout", "columns", "layers", "pad_row"))
def engram_hash(
    staged: jax.Array,
    ids: jax.Array,
    table: jax.Array,
    heads: jax.Array,
    *,
    layout: EngramStaging,
    columns: tuple[int, ...],
    layers: int,
    pad_row: int,
) -> jax.Array:
    """Every local head's Engram row of each token of a chunk.

    Args:
        staged: `[layout.size]` int32 (`EngramStaging`).
        ids: `[T]` int32 token ids of the chunk.
        table: `[V + 1, 128]` int32, `pack_term_table`.
        heads: `[C', 128]` int32, `head_params` of the columns.
        layout: The staged buffer's layout.
        columns: Each column's Engram layer (its index in `table`'s terms).
        layers: Engram layers in `table`.
        pad_row: The pad id, whose terms blocked positions take.

    Returns:
        `[C', T']` int32, `T` rounded up to 128: row `c < C` is column `c`'s
        table row of each token, row `C` 1 for tokens with buckets.
    """
    (num_tokens,) = ids.shape
    rows_out = heads.shape[0]
    orders = layout.orders
    padded = pl.cdiv(num_tokens, BLOCK) * BLOCK
    assert staged.shape == (layout.size,), (staged.shape, layout)
    assert padded <= layout.max_tokens, (num_tokens, layout)
    assert len(columns) < rows_out, (columns, heads.shape)
    assert table.shape[1] == LANES and heads.shape[1] == LANES
    tokens = staged[: layout.lookback].reshape(orders + 1, layout.max_tokens)
    out_shape = jax.ShapeDtypeStruct((rows_out, padded), jnp.int32)
    kernel = functools.partial(
        _hash_kernel,
        layout=layout,
        num_tokens=num_tokens,
        columns=columns,
        layers=layers,
        pad_row=pad_row,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((orders + 1, padded), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec((rows_out, LANES), lambda i, *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec((rows_out, padded), lambda i, *_: (0, 0)),
            scratch_shapes=[
                # A spare tile past the tokens: the pad id's row, and the
                # lookback rows of tokens a chunk does not have.
                pltpu.VMEM((padded + 8, LANES), jnp.int32),
                pltpu.VMEM((orders, padded + 8, LANES), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=out_shape,
        # A DMA per token, and per id before a chunk, moves one 128-word row.
        cost_estimate=estimate(
            bytes_accessed=(num_tokens + layout.max_reqs) * LANES * 4
            + nbytes(staged, ids, heads, out_shape)
        ),
        name="hy4_flash_engram_hash",
    )(staged, ids, tokens, table, heads)


def _carry_kernel(
    staged,
    windows,
    rejected,
    ids,
    lookback_hbm,
    windows_hbm,
    lookback,
    out_windows,
    sem,
    *,
    layout: EngramStaging,
    width: int,
    num_tokens: int,
):
    reqs, orders = layout.max_reqs, layout.orders
    span = orders + width
    field = layout.carry
    num_rejected = rejected.shape[0]

    def each(r, carry):
        marked = staged[field + r] != 0
        row = jnp.clip(staged[field + reqs + r], 0, reqs - 1)
        index = jnp.clip(staged[field + 2 * reqs + r], 0, num_rejected - 1)
        kept = jnp.clip(staged[field + 3 * reqs + r] - rejected[index], 0, width - 1)
        first = staged[layout.requests + r]
        for m in range(orders):
            carried = windows[row * span + kept + orders - m]
            value = jnp.where(marked, carried, staged[layout.lookback + r * orders + m])
            lookback[r * orders + m] = value
            out_windows[r * span + orders - 1 - m] = value
        for i in range(width):
            token = jnp.clip(first + i, 0, num_tokens - 1)
            out_windows[r * span + orders + i] = ids[token]
        return carry

    # Only the chunk's requests: the hash reads no other lookback, and the
    # next step's carry no other window.
    num_reqs = jnp.clip(staged[layout.num_reqs], 0, reqs)
    lax.fori_loop(0, num_reqs, each, 0)
    copies = [
        pltpu.make_async_copy(lookback, lookback_hbm, sem.at[0]),
        pltpu.make_async_copy(out_windows, windows_hbm, sem.at[1]),
    ]
    for c in copies:
        c.start()
    for c in copies:
        c.wait()


@functools.partial(jax.jit, static_argnames=("layout", "width"))
def engram_carry(
    staged: jax.Array,
    windows: jax.Array,
    rejected: jax.Array,
    ids: jax.Array,
    *,
    layout: EngramStaging,
    width: int,
) -> tuple[jax.Array, jax.Array]:
    """The lookbacks of a step under async scheduling with speculative
    decoding, and its windows for the next step.

    A request whose carry field `marked` is set continues the window of its
    last chunk (`windows` row `row`), which kept `kept` = its `drafts` less
    `rejected[index]` (clamped to `[0, width)`): its lookback is that
    window's ids before position `kept + 1`, the latest first. Others keep
    the staged lookback. Only the chunk's requests have their lookbacks and
    windows written.

    Args:
        staged: `[layout.size]` int32 (`EngramStaging`).
        windows: `[max_reqs * (orders + width)]` int32, the last step's
            result: each request's lookback, oldest first, then its chunk's
            first `width` ids.
        rejected: `[N]` int32, the runner's rejected count per request of
            the last step.
        ids: `[T]` int32 token ids of this chunk.
        layout: The staged buffer's layout.
        width: Tokens a window keeps, `num_speculative_tokens + 1`.

    Returns:
        `[max_reqs * orders]` lookbacks (`staged`'s layout) and this step's
        windows (`windows`' layout).
    """
    (num_tokens,) = ids.shape
    reqs, orders = layout.max_reqs, layout.orders
    span = orders + width
    assert staged.shape == (layout.size,), (staged.shape, layout)
    assert windows.shape == (reqs * span,), (windows.shape, reqs, span)
    out_shape = (
        jax.ShapeDtypeStruct((reqs * orders,), jnp.int32),
        jax.ShapeDtypeStruct((reqs * span,), jnp.int32),
    )
    return pl.pallas_call(
        functools.partial(
            _carry_kernel, layout=layout, width=width, num_tokens=num_tokens
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=[],
            out_specs=(
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ),
            scratch_shapes=[
                pltpu.SMEM((reqs * orders,), jnp.int32),
                pltpu.SMEM((reqs * span,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=out_shape,
        cost_estimate=estimate(
            bytes_accessed=nbytes(staged, windows, rejected, ids, *out_shape)
        ),
        name="hy4_flash_engram_carry",
    )(staged, windows, rejected, ids)
