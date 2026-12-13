# SPDX-License-Identifier: Apache-2.0
"""The decode Engram preparation (``engram_hash.engram_prep``) as one kernel.

At decode sizes ``engram_prep`` is about seventy XLA ops on a few hundred
integers, each its own HBM round trip. This kernel takes the per-token inputs
in SMEM (packed into one array: one copy instead of one per operand), fetches
the 128-entry tiles of the token map, block table and slot cache it reads
with DMAs (a 1-D HBM slice must start and end on a 128-entry boundary, as in
``tile_scatter``), derives slots and n-gram sources with scalar code, writes
the slot cache in place and hashes every (layer, n-gram, head) column with
vector integer math.

Equal to ``engram_prep(..., tiles=True)`` bit for bit: the cache write keeps
``tile_scatter``'s semantics (the last duplicate wins, slots outside the
cache are dropped) and the hash reads the cache after this step's writes.
tests/kernels/test_dsv41_engram_prep.py checks it against the XLA program.
``query_start_loc`` must be non-decreasing and positions non-negative, as the
runner builds them.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.engram_hash import LIMB_BITS, LIMBS

LANES = 128
# The scalar code is unrolled per token: decode buckets only.
MAX_TOKENS = 32


def supported(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    cache: jax.Array,
    input_ids: jax.Array,
    query_start_loc: jax.Array,
    lookback_token_ids: jax.Array,
    block_tables: jax.Array,
    num_reqs: int,
    lookback_depth: int,
) -> bool:
    """Whether ``engram_prep_kernel`` handles these shapes.

    Its SMEM scratch is 4 * (2 * T * (N + 1) + T * N + T) * 128 bytes plus a
    few hundred words: 245 KiB at T = 32 and N = 4 n-gram shifts.
    """
    return (
        0 < input_ids.shape[0] <= MAX_TOKENS
        and num_reqs > 0
        and query_start_loc.shape[0] == num_reqs + 1
        and lookback_token_ids.shape == (num_reqs, lookback_depth)
        and (limbs.shape[1] - 1) * primes.shape[-1] <= LANES
        and block_tables.size % num_reqs == 0
        and block_tables.size % LANES == 0
        and token_map.shape[0] % LANES == 0
        and cache.shape[0] >= LANES
    )


def _tile(index):
    """Start of the 128-entry tile holding ``index`` (>= 0)."""
    return pl.multiple_of(index & -LANES, LANES)


def _lane(index):
    return index & (LANES - 1)


def _divmod(value, divisor: int):
    """(value // divisor, value % divisor) of a non-negative int32 scalar."""
    if divisor & (divisor - 1):
        return value // divisor, value % divisor
    return value >> (divisor.bit_length() - 1), value & (divisor - 1)


def _kernel(
    scalars,
    *refs,
    count,
    num_reqs,
    width,
    depth,
    block_size,
    pad_id,
    dead_id,
    sentinel,
    vocab,
    size,
    layers,
    ngram,
    heads,
):
    body = size - size % LANES
    if body < size:
        tail_in, token_map, table, _cache_in, cache, hashes, tail = refs[:7]
    else:
        token_map, table, _cache_in, cache, hashes = refs[:5]
        tail_in = tail = None
    tm_buf, tb_buf, wc_buf, fc_buf, ints, sem = refs[-6:]
    columns = (ngram - 1) * heads
    # Offsets in the packed scalars (engram_prep_kernel's order).
    ids_at, pos_at, qsl_at = 0, count, 2 * count
    lookback_at = qsl_at + num_reqs + 1
    limbs_at = lookback_at + num_reqs * depth
    primes_at = limbs_at + layers * ngram * LIMBS
    offsets_at = primes_at + layers * columns
    # ints: per token [request, chunk position, mapped id, write slot], per
    # (token, shift) [flags, lookback id, fallback slot], per token whether
    # it heads a run of writes into one tile, and a DMA count.
    req_at, cpos_at, mapped_at, wslot_at = 0, count, 2 * count, 3 * count
    flags_at = 4 * count
    looked_at = flags_at + count * ngram
    fslot_at = looked_at + count * ngram
    head_at = fslot_at + count * ngram
    loads_at = head_at + count
    if tail is not None:
        for e in range(size - body):
            tail[e] = tail_in[e]

    def ids(t):
        return scalars[ids_at + t]

    def pos(t):
        # Positions are non-negative; the clamp keeps every address in range.
        return jnp.maximum(scalars[pos_at + t], 0)

    def copy(src, dst):
        return pltpu.make_async_copy(src, dst, sem)

    def wait(n, src, dst):
        @pl.loop(0, n)
        def _(_):
            copy(src.at[pl.ds(0, LANES)], dst.at[pl.ds(0, LANES)]).wait()

    def lookback_token(looked):
        return jnp.clip(jnp.maximum(looked, 0), 0, vocab - 1)

    def fallback_entry(t, past):
        logical = jnp.clip(past, 0, width * block_size - 1)
        column, offset = _divmod(logical, block_size)
        return offset, ints[req_at + t] * width + column

    # Requests (from the non-decreasing query starts), chunk positions, and
    # every token-map and block-table tile the sources read, issued at once.
    def advance(t, request):
        return jax.lax.while_loop(
            lambda r: (
                (r < num_reqs) & (scalars[qsl_at + jnp.minimum(r + 1, num_reqs)] <= t)
            ),
            lambda r: r + 1,
            request,
        )

    ints[loads_at] = 0
    request = jnp.int32(0)
    for t in range(count):
        request = advance(t, request)
        req = jnp.minimum(request, num_reqs - 1)
        ints[req_at + t] = req
        cpos = pos(jnp.minimum(scalars[qsl_at + req], count - 1))
        ints[cpos_at + t] = cpos
        token = jnp.clip(ids(t), 0, vocab - 1)
        copy(
            token_map.at[pl.ds(_tile(token), LANES)],
            tm_buf.at[pl.ds(t * LANES, LANES)],
        ).start()
        entry = req * width + jnp.minimum(_divmod(pos(t), block_size)[0], width - 1)
        copy(
            table.at[pl.ds(_tile(entry), LANES)],
            tb_buf.at[pl.ds(t * LANES, LANES)],
        ).start()
        for s in range(ngram):
            at = count + t * ngram + s
            past = pos(t) - s
            in_chunk = past >= cpos
            cols = cpos - 1 - past
            looked = scalars[lookback_at + req * depth + jnp.clip(cols, 0, depth - 1)]
            known = ~in_chunk & (cols >= 0) & (cols < depth) & (looked >= 0)
            ints[flags_at + t * ngram + s] = in_chunk.astype(jnp.int32) | (
                known.astype(jnp.int32) << 1
            )
            ints[looked_at + t * ngram + s] = looked

            # Only what a shift's source reads: its lookback token's mapping,
            # or the block of its slot-cache fallback.
            @pl.when(known)
            def _(at=at, looked=looked):
                ints[loads_at] += 1
                copy(
                    token_map.at[pl.ds(_tile(lookback_token(looked)), LANES)],
                    tm_buf.at[pl.ds(at * LANES, LANES)],
                ).start()

            @pl.when(~in_chunk & ~known)
            def _(at=at, past=past, t=t):
                ints[loads_at] += 1
                _, entry = fallback_entry(t, past)
                copy(
                    table.at[pl.ds(_tile(entry), LANES)],
                    tb_buf.at[pl.ds(at * LANES, LANES)],
                ).start()

    wait(2 * count + ints[loads_at], token_map, tm_buf)

    # Mapped ids, write slots (engram_prep) and fallback slots; then the cache
    # tiles of both, read before anything is written.
    def in_body(slot):
        return (slot >= 0) & (slot < body)

    qend = scalars[qsl_at + num_reqs]
    ints[loads_at] = 0
    for t in range(count):
        token = jnp.clip(ids(t), 0, vocab - 1)
        mapped = tm_buf[t * LANES + _lane(token)]
        ints[mapped_at + t] = jnp.where(ids(t) == sentinel, dead_id, mapped)
        column, offset = _divmod(pos(t), block_size)
        entry = ints[req_at + t] * width + jnp.minimum(column, width - 1)
        block = tb_buf[t * LANES + _lane(entry)]
        slot = jnp.where(t >= qend, -1, block * block_size + offset)
        ints[wslot_at + t] = slot
        # One copy per run of writes into one tile (a request's tokens).
        head = in_body(slot)
        if t:
            previous = ints[wslot_at + t - 1]
            head &= ~in_body(previous) | (_tile(previous) != _tile(slot))
        ints[head_at + t] = head.astype(jnp.int32)

        @pl.when(head)
        def _(t=t, slot=slot):
            ints[loads_at] += 1
            copy(
                cache.at[pl.ds(_tile(slot), LANES)],
                wc_buf.at[pl.ds(t * LANES, LANES)],
            ).start()

        for s in range(ngram):
            at = count + t * ngram + s
            flags = ints[flags_at + t * ngram + s]
            offset, entry = fallback_entry(t, pos(t) - s)
            block = tb_buf[at * LANES + _lane(entry)]
            fslot = jnp.clip(block * block_size + offset, 0, size - 1)
            ints[fslot_at + t * ngram + s] = fslot

            @pl.when((flags == 0) & (fslot < body))
            def _(at=at, fslot=fslot):
                ints[loads_at] += 1
                copy(
                    cache.at[pl.ds(_tile(fslot), LANES)],
                    fc_buf.at[pl.ds((at - count) * LANES, LANES)],
                ).start()

    wait(ints[loads_at], cache, wc_buf)

    # Slot-cache write: every copy of a written tile takes all writes landing
    # in it in token order (the last duplicate wins), then goes back.
    for t in range(count):
        slot = ints[wslot_at + t]
        start = _tile(jnp.maximum(slot, 0))

        @pl.when(ints[head_at + t] == 1)
        def _(t=t, start=start):
            @pl.loop(0, count)
            def _(u):
                other = ints[wslot_at + u]

                @pl.when((other >= start) & (other < start + LANES))
                def _():
                    wc_buf[t * LANES + other - start] = ints[mapped_at + u]

            copy(
                wc_buf.at[pl.ds(t * LANES, LANES)],
                cache.at[pl.ds(start, LANES)],
            ).start()

        if tail is not None:

            @pl.when((slot >= body) & (slot < size))
            def _(t=t, slot=slot):
                tail[slot - body] = ints[mapped_at + t]

    # n-gram sources, as [count, LANES] rows per shift. A fallback read the
    # cache before the writes, so the last write to its slot replaces it.
    shape = (count, LANES)
    row = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    sources = [jnp.zeros(shape, jnp.int32) for _ in range(ngram)]
    for t in range(count):
        blocked = jnp.bool_(False)
        for s in range(ngram):
            at = count + t * ngram + s
            flags = ints[flags_at + t * ngram + s]
            in_chunk, known = (flags & 1) == 1, (flags & 2) == 2
            past = pos(t) - s
            looked = ints[looked_at + t * ngram + s]
            window = jnp.where(
                looked == sentinel,
                dead_id,
                tm_buf[at * LANES + _lane(lookback_token(looked))],
            )
            fslot = ints[fslot_at + t * ngram + s]
            fallback = fc_buf[(at - count) * LANES + _lane(fslot)]
            if tail is not None:
                fallback = jnp.where(
                    fslot >= body, tail[jnp.maximum(fslot - body, 0)], fallback
                )

            def overwrite(u, value, fslot=fslot):
                return jnp.where(
                    ints[wslot_at + u] == fslot, ints[mapped_at + u], value
                )

            fallback = jax.lax.cond(
                flags == 0,
                lambda v: jax.lax.fori_loop(0, count, overwrite, v),
                lambda v: v,
                fallback,
            )
            batch = ints[mapped_at + max(t - s, 0)]
            source = jnp.where(in_chunk, batch, jnp.where(known, window, fallback))
            blocked = blocked | (past < 0) | (source == dead_id)
            sources[s] = jnp.where(
                row == t, jnp.where(blocked, pad_id, source), sources[s]
            )
    sources = [s.astype(jnp.uint32) for s in sources]

    # engram_hash._product / _remainder per layer, (n-gram, head) on lanes.
    for layer in range(layers):
        highs = []
        for n in range(ngram):
            high = jnp.zeros(shape, jnp.uint32)
            low = jnp.zeros(shape, jnp.uint32)
            for i in range(LIMBS):
                limb = scalars[limbs_at + (layer * ngram + n) * LIMBS + i]
                part = sources[n] * limb.astype(jnp.uint32)
                shift = LIMB_BITS * i
                if shift == 0:
                    part_high, part_low = jnp.zeros_like(part), part
                elif shift < 32:
                    part_high, part_low = part >> (32 - shift), part << shift
                else:
                    part_high, part_low = part << (shift - 32), jnp.zeros_like(part)
                total = low + part_low
                high = high + part_high + (total < low).astype(jnp.uint32)
                low = total
            if n:
                high, low = highs[-1][0] ^ high, highs[-1][1] ^ low
            highs.append((high, low))
        word_high = jnp.zeros(shape, jnp.uint32)
        word_low = jnp.zeros(shape, jnp.uint32)
        prime = jnp.ones(shape, jnp.uint32)
        offset = jnp.zeros(shape, jnp.int32)
        for s in range(1, ngram):
            group = (lane >= (s - 1) * heads) & (lane < s * heads)
            word_high = jnp.where(group, highs[s][0], word_high)
            word_low = jnp.where(group, highs[s][1], word_low)
        for column in range(columns):
            here = lane == column
            value = scalars[primes_at + layer * columns + column]
            prime = jnp.where(here, value.astype(jnp.uint32), prime)
            offset = jnp.where(
                here, scalars[offsets_at + layer * columns + column], offset
            )
        # (rest * 256 + byte) % prime with rest < prime < 2**24: the f32
        # quotient estimate is within 1 of the true quotient (< 256), and one
        # correction each way makes it exact (VPU integer division is serial).
        prime_f = prime.astype(jnp.int32).astype(jnp.float32)
        scale, inverse = 256.0 / prime_f, 1.0 / prime_f
        rest = jnp.zeros(shape, jnp.uint32)
        for word in (word_high, word_low):
            for shift in (24, 16, 8, 0):
                byte = (word >> shift) & 0xFF
                value = rest * 256 + byte
                estimate = (
                    rest.astype(jnp.int32).astype(jnp.float32) * scale
                    + byte.astype(jnp.int32).astype(jnp.float32) * inverse
                )
                quotient = jnp.clip(jnp.floor(estimate), 0.0, 256.0)
                product = quotient.astype(jnp.int32).astype(jnp.uint32) * prime
                product = jnp.where(product > value, product - prime, product)
                rest = value - product
                rest = jnp.where(rest >= prime, rest - prime, rest)
        hashes[:, layer, :] = (rest.astype(jnp.int32) + offset)[:, :columns]

    @pl.loop(0, count)
    def _(t):
        @pl.when(ints[head_at + t] == 1)
        def _():
            copy(wc_buf.at[pl.ds(0, LANES)], cache.at[pl.ds(0, LANES)]).wait()


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_reqs",
        "lookback_depth",
        "block_size",
        "pad_id",
        "dead_id",
        "sentinel",
    ),
)
def engram_prep_kernel(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    cache: jax.Array,
    input_ids: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    lookback_token_ids: jax.Array,
    block_tables: jax.Array,
    *,
    num_reqs: int,
    lookback_depth: int,
    block_size: int,
    pad_id: int,
    dead_id: int,
    sentinel: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``engram_prep(..., tiles=True)``: (written cache, hashes, keep)."""
    count = input_ids.shape[0]
    layers, ngram = limbs.shape[:2]
    heads = primes.shape[-1]
    size = cache.shape[0]
    body = size - size % LANES
    # The kernel fetches only the tiles it reads: keep XLA from prefetching
    # the whole tables into VMEM ahead of it.
    table = pltpu.with_memory_space_constraint(
        block_tables.astype(jnp.int32).reshape(-1), pltpu.HBM
    )
    token_map = pltpu.with_memory_space_constraint(token_map, pltpu.HBM)
    scalars = jnp.concatenate(
        [
            a.astype(jnp.int32).reshape(-1)
            for a in (
                input_ids,
                positions,
                query_start_loc,
                lookback_token_ids,
                limbs,
                primes,
                offsets,
            )
        ]
    )
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    kernel = functools.partial(
        _kernel,
        count=count,
        num_reqs=num_reqs,
        width=table.shape[0] // num_reqs,
        depth=lookback_depth,
        block_size=block_size,
        pad_id=pad_id,
        dead_id=dead_id,
        sentinel=sentinel,
        vocab=token_map.shape[0],
        size=size,
        layers=layers,
        ngram=ngram,
        heads=heads,
    )
    tiles = count * (ngram + 1)
    scratch = [
        pltpu.SMEM((tiles * LANES,), jnp.int32),
        pltpu.SMEM((tiles * LANES,), jnp.int32),
        pltpu.SMEM((count * LANES,), jnp.int32),
        pltpu.SMEM((count * ngram * LANES,), jnp.int32),
        pltpu.SMEM((5 * count + 3 * count * ngram + 1,), jnp.int32),
        pltpu.SemaphoreType.DMA(()),
    ]
    cache_out = jax.ShapeDtypeStruct(cache.shape, cache.dtype)
    hashes_out = jax.ShapeDtypeStruct((count, layers, (ngram - 1) * heads), jnp.int32)
    if body == size:
        cache, hashes = pl.pallas_call(
            kernel,
            out_shape=(cache_out, hashes_out),
            in_specs=[smem] + [hbm] * 3,
            out_specs=(hbm, vmem),
            scratch_shapes=scratch,
            input_output_aliases={3: 0},
            name="engram_prep",
            # Every dynamic index is clamped into its buffer above.
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        )(scalars, token_map, table, cache)
    else:
        # The partial last tile is shorter than the smallest DMA; it goes
        # through SMEM and back, as in tile_scatter.
        cache, hashes, tail = pl.pallas_call(
            kernel,
            out_shape=(
                cache_out,
                hashes_out,
                jax.ShapeDtypeStruct((size - body,), jnp.int32),
            ),
            in_specs=[smem] * 2 + [hbm] * 3,
            out_specs=(hbm, vmem, smem),
            scratch_shapes=scratch,
            input_output_aliases={4: 0},
            name="engram_prep",
            # Every dynamic index is clamped into its buffer above.
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        )(scalars, cache[body:], token_map, table, cache)
        cache = jax.lax.dynamic_update_slice(cache, tail, (body,))
    return cache, hashes, input_ids != sentinel
