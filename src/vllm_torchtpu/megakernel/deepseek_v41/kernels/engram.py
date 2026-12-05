# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram (layers 1 and 14) with the hash tables sharded by column, in HBM or
in pinned host memory.

A position's n-gram sources are the compressed ids of the tokens at ``p,
p-1, p-2, p-3``; it hashes into 24 columns per layer (n-gram order ``k`` =
2, 3, 4 times 8 heads; column ``c = (k - 2) * 8 + head``), each a prime-sized
range of the layer's FP8 table. Kernel rank ``k`` holds columns ``3s .. 3s +
2`` of both layers, ``s = shard_of_rank[k]`` (the stock head shard of TP rank
``s``: one contiguous row range of each table).

Per step, on every rank (:class:`Engram`):

1. :meth:`Engram.hash` (once for both layers): the step's ids through the
   compressed-vocab map (128-word DMAs of the map into SMEM), the sources of
   every row (earlier rows of the same request for verify rows, else the
   request's ``prior`` ids, see :func:`resolve_prior`; blocked from a negative
   position or a dead token on), then the stock exact 64-bit hash on uint32
   pairs (15-bit multiplier limbs, rolling XOR, remainder by bytes) for this
   rank's six columns, as local table rows in SMEM.
2. :meth:`Engram.gather` (per layer): one 1 KiB DMA per (row, column) of the
   packed table (:func:`pack_table_shard`), the row's 66 words rotated to
   lane 0, then an all-gather of every rank's ``[3, rows, 128]`` words.
   With host tables (:class:`HostTableSpec`) :meth:`Engram.start_host_gather`
   issues every row's 4 KiB host tile of both layers into HBM staging right
   after the hash, and :meth:`Engram.gather_host` takes each row's two lines
   from its staged tile instead.
3. :meth:`Engram.dequant`: FP8 bytes times the E8M0 power of two, rounded
   once to BF16 (the stock ``dequant_fp8_rows``), into ``[rows, 6144]``.
4. ``wkv`` (replicated, stock per-channel FP8 with ``divide`` row
   quantization: :class:`dense.DenseStream`) into ``[rows, 25600]`` BF16, or
   with ``EngramSpec.kv_chunked`` in five 5120-column parts (the value, then
   each copy's key) through one ``[rows, 5120]`` key buffer and the value
   (:meth:`Engram.project_inject`: the parts back to back on one ring, the
   LHS quantized once), the same products. With
   ``EngramSpec.copy_parallel`` too each rank projects one copy's key and the
   value (two parts): its copy's gates reach the others by an all-gather
   (:meth:`Engram.project_inject_copies`), the same bits.
5. :meth:`Engram.inject`: per hc copy, the stock gate (``((h * q) * k) *
   key`` summed, times both inverse RMS factors and ``5120 ** -0.5``, signed
   square root, sigmoid, times the keep mask) and ``h + gate * value`` in
   FP32, BF16 into the residual. The sums run in this kernel's order.

Packed table rows are 66 words: 64 words of FP8 bytes, word ``w`` holding
elements ``w, w + 64, w + 128, w + 192`` in bytes 0..3, then the 8 E8M0 scale
bytes little-endian. Row ``r`` starts at word ``66 r`` of a ``[lines, 128]``
int32 array (264 bytes per row, the stock bytes).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import collectives, dense
from .common import round_up

BF16, F32, I32, U32 = jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint32
LANES = 128
HC = 4
HIDDEN = 5120
NGRAM = 4  # sources per position (2-, 3- and 4-grams)
HEADS = 8
COLUMNS = (NGRAM - 1) * HEADS
HEAD_DIM = 256
BLOCK = 32  # E8M0 scale block
ROW_WORDS = HEAD_DIM // 4 + HEAD_DIM // BLOCK // 4  # 66
# Host tables: a host DMA moves whole (8, 128) int32 tiles (4 KiB), so rows are
# packed 15 to a tile (990 of 1024 words).
HOST_TILE_LINES = 8
HOST_TILE_WORDS = HOST_TILE_LINES * 128
HOST_ROWS_PER_TILE = HOST_TILE_WORDS // ROW_WORDS  # 15
LAYERS = 2  # Engram layers (1 and 14)
LIMB_BITS = 15
LIMBS = 4
DEAD_ID = -1
INVALID_SCALE = 255
VMEM_LIMIT = 60 << 20


@dataclasses.dataclass(frozen=True)
class EngramSpec:
    """One host's Engram: ``rows`` real rows, ``requests`` requests,
    ``ranks`` table shards (``COLUMNS / ranks`` columns each)."""

    rows: int
    requests: int
    ranks: int = 8
    pad_id: int = 2  # token_map[engram_pad_token_id]
    sentinel: int = 129264  # image sentinel token id
    eps: float = 1e-20
    clamp: float = 1e-6
    wkv_chunk_columns: int = 256
    wkv_depth: int = 4
    # The table shard (columns ``3 s .. 3 s + 2``) kernel rank ``k`` holds:
    # serving reads the stock TP-rank shards, so it is the TP rank on that
    # device (empty or None: shard = rank).
    shard_of_rank: tuple[int, ...] | None = None
    # kv in parts: the value and one key at a time instead of [rows, 25600].
    kv_chunked: bool = False
    # Each rank projects one hc copy's key; the gates are all-gathered.
    copy_parallel: bool = False

    def __post_init__(self):
        if self.copy_parallel and (not self.kv_chunked or self.ranks % HC):
            raise ValueError("copy_parallel takes kv parts and ranks in fours")
        if COLUMNS % self.ranks:
            raise ValueError(f"{COLUMNS} columns do not split over {self.ranks} ranks")
        if self.shard_of_rank and sorted(self.shard_of_rank) != list(range(self.ranks)):
            raise ValueError(
                f"shard_of_rank {self.shard_of_rank} is not a permutation of "
                f"{self.ranks} ranks"
            )

    @property
    def shards(self) -> tuple[int, ...]:
        """``shard_of_rank`` (identity when unset)."""
        return self.shard_of_rank or tuple(range(self.ranks))

    @property
    def rank_of_shard(self) -> tuple[int, ...]:
        out = [0] * self.ranks
        for rank, shard in enumerate(self.shards):
            out[shard] = rank
        return tuple(out)

    @property
    def cols(self) -> int:
        return COLUMNS // self.ranks

    @property
    def padded_rows(self) -> int:
        """Rows padded to whole BF16 tiles (16)."""
        return round_up(self.rows, 16)

    @property
    def lanes(self) -> int:
        return round_up(self.rows, LANES)

    @property
    def hash_rows(self) -> int:
        """Sublane rows of the hashed local ids: LAYERS x cols, padded."""
        return round_up(LAYERS * self.cols, 8)

    @property
    def wkv(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.padded_rows,
            k=COLUMNS * HEAD_DIM,
            n=(HC + 1) * HIDDEN,
            quant="divide",
            chunk_columns=self.wkv_chunk_columns,
            depth=self.wkv_depth,
        )

    @property
    def wkv_part(self) -> dense.DenseSpec:
        """One 5120-column part of ``wkv`` (``kv_chunked``)."""
        return dataclasses.replace(self.wkv, n=HIDDEN)

    @property
    def gather_spec(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(
            rows=self.cols * self.padded_rows, lanes=LANES, dtype=I32, ranks=self.ranks
        )

    @property
    def gate_spec(self) -> collectives.AllGatherSpec:
        """``copy_parallel``: a copy's gates, one row each (lane 0)."""
        return collectives.AllGatherSpec(
            rows=self.padded_rows, lanes=LANES, ranks=self.ranks
        )

    def scratch(self) -> dict[str, Any]:
        rows, lanes = self.padded_rows, self.lanes
        out = {
            "map_buf": pltpu.SMEM((rows, LANES), I32),
            "mapped": pltpu.SMEM((rows,), I32),
            "sources": pltpu.SMEM((8, lanes), I32),
            "sources_v": pltpu.VMEM((8, lanes), I32),
            "local_v": pltpu.VMEM((self.hash_rows, lanes), I32),
            "local": pltpu.SMEM((self.hash_rows, lanes), I32),
            "windows": pltpu.VMEM((self.cols, rows, 2, LANES), I32),
            "send": pltpu.VMEM((self.cols * rows, LANES), I32),
            "keep_v": pltpu.VMEM((rows, LANES), F32),
            "embedded": pltpu.VMEM((rows, COLUMNS * HEAD_DIM), BF16),
            "qk": pltpu.VMEM((2 * HC, HIDDEN), F32),
            "sem": pltpu.SemaphoreType.DMA((4,)),
        }
        if self.kv_chunked:
            out["kv_value"] = pltpu.VMEM((rows, HIDDEN), BF16)
            out["kv_key"] = pltpu.VMEM((rows, HIDDEN), BF16)
        else:
            out["kv"] = pltpu.VMEM((rows, (HC + 1) * HIDDEN), BF16)
        out.update({"ag_" + k: v for k, v in self.gather_spec.scratch().items()})
        if self.copy_parallel:
            out.update({"gate_" + k: v for k, v in self.gate_spec.scratch().items()})
        wkv = self.wkv_part if self.kv_chunked else self.wkv
        out.update({"wkv_" + k: v for k, v in wkv.scratch().items()})
        return out

    def host_scratch(self) -> dict[str, Any]:
        """Extra scratch of the host-table variant: one DMA semaphore per
        layer for its host tiles."""
        return {"host_sem": pltpu.SemaphoreType.DMA((LAYERS,))}

    @property
    def staging_shape(self) -> tuple[int, ...]:
        """The host variant's HBM staging buffer (caller-provided, ``pl.ANY``):
        one 4 KiB tile per (layer, local column, row), int32."""
        return (LAYERS, self.cols, self.padded_rows, HOST_TILE_LINES, LANES)

    def staging_bytes(self) -> int:
        return math.prod(self.staging_shape) * 4

    def _bytes(self, smem: bool) -> int:
        total = 0
        for name, ref in self.scratch().items():
            if name.endswith("sem"):
                continue
            if ("smem" in str(ref.memory_space).lower()) == smem:
                total += math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
        return total

    def vmem_bytes(self) -> int:
        """Scratch VMEM (the caller's residual not included)."""
        return self._bytes(smem=False)

    def smem_bytes(self) -> int:
        return self._bytes(smem=True)


# -- hash constants (host side) -----------------------------------------------


@dataclasses.dataclass(frozen=True)
class HashTables:
    """Host-side Engram hash constants of the model (upstream ``EngramLayout``,
    ``compute_hash_multipliers``): ``multipliers`` [LAYERS, NGRAM] int64,
    ``primes`` [LAYERS, COLUMNS], ``offsets`` [LAYERS, COLUMNS] (column ``c``'s
    first row in the layer table), ``rows`` per layer table."""

    multipliers: np.ndarray
    primes: np.ndarray
    offsets: np.ndarray

    def limbs(self) -> np.ndarray:
        mask = (1 << LIMB_BITS) - 1
        m = np.asarray(self.multipliers, np.int64)
        if m.min() < 0 or m.max() >= 2 ** (LIMB_BITS * LIMBS):
            raise ValueError("multipliers exceed the limb range")
        return np.stack([(m >> (LIMB_BITS * i)) & mask for i in range(LIMBS)], -1)

    def shard_start(self, layer: int, rank: int, cols: int) -> int:
        return int(self.offsets[layer, rank * cols])

    def shard_rows(self, layer: int, rank: int, cols: int) -> int:
        start = rank * cols
        return int(np.sum(self.primes[layer, start : start + cols]))

    def rank_constants(
        self, ranks: int, shard_of_rank: tuple[int, ...] | None = None
    ) -> np.ndarray:
        """Per-rank SMEM constants ``[ranks, 64]`` int32 (row ``k`` for kernel
        rank ``k``, of its shard ``shard_of_rank[k]``): limbs (2 x 4 x 4),
        then per (layer, local column) the prime, the local offset (column
        offset minus the shard's first row) and the n-gram order index."""
        cols = COLUMNS // ranks
        limbs = self.limbs().astype(np.int64).reshape(-1)
        out = np.zeros((ranks, 64), np.int64)
        for rank in range(ranks):
            shard = shard_of_rank[rank] if shard_of_rank is not None else rank
            row = list(limbs)
            for layer in range(LAYERS):
                start = self.shard_start(layer, shard, cols)
                for i in range(cols):
                    c = shard * cols + i
                    row += [
                        int(self.primes[layer, c]),
                        int(self.offsets[layer, c]) - start,
                        c // HEADS,
                    ]
            out[rank, : len(row)] = row
        if out.max() >= 2**31:
            raise ValueError("hash constants exceed int32")
        return out.astype(np.int32)


LIMB_BASE = 0
COLUMN_BASE = LAYERS * NGRAM * LIMBS  # 32


def layout_tables(
    layer_ids,
    vocab_size: int,
    compressed_vocab: int,
    max_ngram: int = NGRAM,
    heads: int = HEADS,
) -> HashTables:
    """The upstream layout and multipliers (``EngramLayout``,
    ``find_next_prime``, ``compute_hash_multipliers``) for a config."""

    def is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        f = 3
        while f * f <= n:
            if n % f == 0:
                return False
            f += 2
        return True

    seen: set[int] = set()
    primes = []
    for _ in layer_ids:
        layer = []
        for _ in range(max_ngram - 1):
            current = vocab_size - 1
            for _ in range(heads):
                candidate = current + 1
                while not is_prime(candidate) or candidate in seen:
                    candidate += 1
                current = candidate
                seen.add(current)
                layer.append(current)
        primes.append(layer)
    primes = np.array(primes, np.int64)
    offsets = np.concatenate(
        [np.zeros((len(layer_ids), 1), np.int64), np.cumsum(primes, 1)[:, :-1]], 1
    )
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    multipliers = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(0, bound, size=(max_ngram,), dtype=np.int64)
        multipliers.append(values * 2 + 1)
    return HashTables(np.array(multipliers), primes, offsets)


# -- vector hash (uint32 pairs, the stock ``engram_hash`` arithmetic) --------


def _product(value, limbs):
    """64-bit ``value * multiplier`` as (high, low) uint32; ``limbs`` four
    uint32 scalars (15 bits each)."""
    high = jnp.zeros_like(value)
    low = jnp.zeros_like(value)
    for i in range(LIMBS):
        part = value * limbs[i]
        shift = LIMB_BITS * i
        if shift == 0:
            part_high, part_low = jnp.zeros_like(part), part
        elif shift < 32:
            part_high, part_low = part >> (32 - shift), part << shift
        else:
            part_high, part_low = part << (shift - 32), jnp.zeros_like(part)
        total = low + part_low
        high = high + part_high + (total < low).astype(U32)
        low = total
    return high, low


def _remainder(high, low, prime):
    """(high * 2^32 + low) mod prime, prime < 2^24."""
    rest = jnp.zeros_like(high)
    for word in (high, low):
        for shift in (24, 16, 8, 0):
            rest = (rest * 256 + ((word >> shift) & 0xFF)) % prime
    return rest


def rolling_hashes(sources, limbs_of):
    """(high, low) of the 2-, 3- and 4-gram rolling products of one layer:
    ``sources`` [NGRAM, L] uint32, ``limbs_of(s)`` the limbs of source ``s``."""
    terms = [_product(sources[s : s + 1], limbs_of(s)) for s in range(NGRAM)]
    high, low = terms[0]
    out = []
    for s in range(1, NGRAM):
        high, low = high ^ terms[s][0], low ^ terms[s][1]
        out.append((high, low))
    return out


# -- the phase ------------------------------------------------------------------


class Engram:
    """The Engram phase of ``spec`` over its scratch ``refs``.

    SMEM operands: ``ids``, ``positions``, ``row_request`` [padded_rows],
    ``chunk_start`` [requests] (position of the request's first row this
    step), ``prior`` [requests * 3] (mapped ids at ``chunk_start - 1 - c``,
    :func:`resolve_prior`), ``consts`` [64] (this rank's
    :meth:`HashTables.rank_constants` row). HBM: ``token_map`` [lines,
    128] int32 (:func:`pack_token_map`).
    """

    def __init__(self, spec: EngramSpec, refs: dict, rank, host_bases=(0, 0)):
        self.spec, self.refs, self.rank = spec, refs, rank
        self.host_bases = host_bases  # each layer's first host tile

    # 1. hash -------------------------------------------------------------------

    def hash(
        self,
        ids,
        positions,
        row_request,
        chunk_start,
        prior,
        consts,
        token_map,
        mapped_out=None,
    ) -> None:
        """Local table rows of this rank's columns for both layers into
        ``refs['local']`` [hash_rows, lanes] (row ``layer * cols + i``);
        ``mapped_out`` (SMEM [padded_rows]) receives the step's mapped ids
        (the slot-cache content the commit writes)."""
        spec, refs = self.spec, self.refs
        rows, lanes = spec.padded_rows, spec.lanes
        map_buf, mapped, sources = refs["map_buf"], refs["mapped"], refs["sources"]
        sem = refs["sem"]
        copies = []
        for t in range(spec.rows):
            copies.append(
                pltpu.make_async_copy(
                    token_map.at[pl.ds(ids[t] // LANES, 1)],
                    map_buf.at[pl.ds(t, 1)],
                    sem.at[0],
                )
            )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

        def row(t, carry):
            token = ids[t]
            live = t < spec.rows
            value = map_buf[jnp.minimum(t, spec.rows - 1), token % LANES]
            value = jnp.where(token == spec.sentinel, DEAD_ID, value)
            mapped[t] = value
            position = positions[t]
            request = row_request[t]
            first = chunk_start[request]
            blocked = (position < 0) | (value == DEAD_ID)
            sources[0, t] = jnp.where(blocked | ~live, spec.pad_id, value)
            for s in range(1, NGRAM):
                past = position - s
                in_chunk = past >= first
                column = jnp.clip(first - 1 - past, 0, NGRAM - 2)
                earlier = mapped[jnp.maximum(t - s, 0)]
                source = jnp.where(
                    in_chunk, earlier, prior[request * (NGRAM - 1) + column]
                )
                blocked = blocked | (past < 0) | (source == DEAD_ID)
                sources[s, t] = jnp.where(blocked | ~live, spec.pad_id, source)
            return carry

        # Rows 4..7 and lanes past ``rows`` hash garbage nobody gathers.
        lax.fori_loop(0, rows, row, 0)
        if mapped_out is not None:

            def publish(t, carry):
                mapped_out[t] = mapped[t]
                return carry

            lax.fori_loop(0, rows, publish, 0)
        copy = pltpu.make_async_copy(sources, refs["sources_v"], sem.at[1])
        copy.start()
        copy.wait()
        values = lax.bitcast_convert_type(refs["sources_v"][...], U32)
        outs = []
        for layer in range(LAYERS):

            def limbs_of(s, layer=layer):
                base = LIMB_BASE + (layer * NGRAM + s) * LIMBS
                return [consts[base + i].astype(U32) for i in range(LIMBS)]

            hashes = rolling_hashes(values[:NGRAM], limbs_of)
            for i in range(spec.cols):
                base = COLUMN_BASE + (layer * spec.cols + i) * 3
                prime = consts[base].astype(U32)
                offset = consts[base + 1].astype(U32)
                order = consts[base + 2]
                high = jnp.where(
                    order == 0,
                    hashes[0][0],
                    jnp.where(order == 1, hashes[1][0], hashes[2][0]),
                )
                low = jnp.where(
                    order == 0,
                    hashes[0][1],
                    jnp.where(order == 1, hashes[1][1], hashes[2][1]),
                )
                outs.append(_remainder(high, low, prime) + offset)
        pad = spec.hash_rows - len(outs)
        local = jnp.concatenate(outs + [jnp.zeros((pad, lanes), U32)] if pad else outs)
        refs["local_v"][...] = lax.bitcast_convert_type(local, I32)
        copy = pltpu.make_async_copy(refs["local_v"], refs["local"], sem.at[1])
        copy.start()
        copy.wait()

    # 2. gather + exchange ------------------------------------------------------

    def _window(self, table, layer: int, i: int, t: int):
        row = self.refs["local"][layer * self.spec.cols + i, t]
        line = (row * (ROW_WORDS // 2)) >> 6  # (66 row) // 128 without overflow
        return pltpu.make_async_copy(
            table.at[pl.ds(line, 2)],
            self.refs["windows"].at[i, t],
            self.refs["sem"].at[2],
        )

    def start_gather(self, table, layer: int) -> None:
        """Issue this rank's row DMAs of ``layer`` (``table`` its packed shard)."""
        for i in range(self.spec.cols):
            for t in range(self.spec.rows):
                self._window(table, layer, i, t).start()

    def gather(self, table, layer: int, slot) -> Any:
        """Wait for :meth:`start_gather`'s rows, align them and all-gather
        every rank's: returns the gathered ref [ranks, cols * padded_rows,
        128] (rank ``r``'s column ``3r + i`` in rows ``i * padded_rows ..``)."""
        spec, refs = self.spec, self.refs
        rows = spec.padded_rows
        lane = lax.broadcasted_iota(I32, (1, LANES), 1)
        send = refs["send"]
        for i in range(spec.cols):
            for t in range(spec.rows):
                self._window(table, layer, i, t).wait()
        if rows > spec.rows:
            for i in range(spec.cols):
                send[pl.ds(i * rows + spec.rows, rows - spec.rows), :] = jnp.zeros(
                    (rows - spec.rows, LANES), I32
                )
        for i in range(spec.cols):
            for t in range(spec.rows):
                row = refs["local"][layer * spec.cols + i, t]
                start = ((row * (ROW_WORDS // 2)) & 63) * 2
                shift = (LANES - start) % LANES
                w = refs["windows"][i, t]
                first = pltpu.roll(w[0:1], shift, axis=1)
                second = pltpu.roll(w[1:2], shift, axis=1)
                send[pl.ds(i * rows + t, 1), :] = jnp.where(
                    lane < LANES - start, first, second
                )
        return self._exchange(slot)

    def _exchange(self, slot) -> Any:
        gather = collectives.AllGather(
            self.spec.gather_spec,
            {k[3:]: v for k, v in self.refs.items() if k.startswith("ag_")},
            self.rank,
        )
        return gather(self.refs["send"][...], slot)

    # 2'. gather from host-resident tables ------------------------------------

    def _host_tile_copy(self, table, staging, layer: int, i: int, t, tile):
        block, column = tile // 8, tile % 8
        return pltpu.make_async_copy(
            table.at[
                pl.ds(pl.multiple_of(block * HOST_TILE_LINES, HOST_TILE_LINES), 8),
                pl.ds(pl.multiple_of(column * LANES, LANES), LANES),
            ],
            staging.at[layer, i, t],
            self.refs["host_sem"].at[layer],
        )

    def _host_row(self, layer: int, i: int, t):
        """(tile, word): the row's host tile and its first word in it."""
        row = self.refs["local"][layer * self.spec.cols + i, t]
        quotient = row // HOST_ROWS_PER_TILE
        word = (row - quotient * HOST_ROWS_PER_TILE) * ROW_WORDS
        bases = self.host_bases
        if isinstance(layer, int):
            base = bases[layer]
        else:  # a traced Engram layer index (0 or 1)
            base = jnp.where(layer == 0, bases[0], bases[1])
        return base + quotient, word

    def _host_word(self, layer: int, i: int, t):
        return self._host_row(layer, i, t)[1]

    def _staged_window(self, staging, layer: int, i: int, t, line):
        return pltpu.make_async_copy(
            staging.at[layer, i, t, pl.ds(jnp.minimum(line, HOST_TILE_LINES - 2), 2)],
            self.refs["windows"].at[i, t],
            self.refs["sem"].at[2],
        )

    def _each_row(self, body) -> None:
        """``body(i, t)`` over this rank's columns and the real rows."""
        for i in range(self.spec.cols):

            def step(t, carry, i=i):
                body(i, t)
                return carry

            lax.fori_loop(0, self.spec.rows, step, 0)

    def start_host_gather(self, table, staging, priority: int = 0) -> None:
        """Issue every host tile DMA of both layers (after :meth:`hash`):
        ``table`` this rank's pinned-host tiles (:class:`HostTableSpec`),
        ``staging`` the HBM buffer of ``spec.staging_shape``; ``priority`` the
        DMA priority of the tiles."""
        for layer in range(LAYERS):

            def issue(i, t, layer=layer):
                tile, _ = self._host_row(layer, i, t)
                copy = self._host_tile_copy(table, staging, layer, i, t, tile)
                copy.start(priority=priority)

            self._each_row(issue)

    def retire_host(self, table, staging, layer: int) -> None:
        """Wait for ``layer``'s host tiles (all of them: one semaphore counts
        bytes, not copies, so no tile may be read before the last lands)."""
        self._each_row(
            lambda i, t: self._host_tile_copy(table, staging, layer, 0, 0, 0).wait()
        )

    def stage_host_rows(self, table, staging, layer: int) -> None:
        """Wait for ``layer``'s host tiles and start each row's two-line copy
        from its staged tile into VMEM; :meth:`gather_host` finishes. The stack
        calls it as soon as the tiles should have landed (before ``layer``'s
        Engram) to hide this second hop."""
        self.retire_host(table, staging, layer)
        self._each_row(
            lambda i, t: self._staged_window(
                staging, layer, i, t, self._host_word(layer, i, t) // LANES
            ).start()
        )

    def gather_host(self, table, staging, layer: int, slot, staged=False) -> Any:
        """``layer``'s rows from the staged host tiles, aligned and all-gathered
        as :meth:`gather` (``staged``: :meth:`stage_host_rows` already ran)."""
        spec, refs = self.spec, self.refs
        rows = spec.padded_rows
        if not staged:
            self.stage_host_rows(table, staging, layer)
        self._each_row(lambda i, t: self._staged_window(staging, 0, 0, 0, 0).wait())
        send = refs["send"]
        if rows > spec.rows:
            for i in range(spec.cols):
                send[pl.ds(i * rows + spec.rows, rows - spec.rows), :] = jnp.zeros(
                    (rows - spec.rows, LANES), I32
                )
        lane = lax.broadcasted_iota(I32, (1, LANES), 1)

        def align(i, t):
            word = self._host_word(layer, i, t)
            line, start = word // LANES, word % LANES
            shift = (LANES - start) % LANES
            w = refs["windows"][i, t]
            # A row in a tile's last line was copied with the line before it.
            head = jnp.where(line == HOST_TILE_LINES - 1, w[1:2], w[0:1])
            first = pltpu.roll(head, shift, axis=1)
            second = pltpu.roll(w[1:2], shift, axis=1)
            send[pl.ds(i * rows + t, 1), :] = jnp.where(
                lane < LANES - start, first, second
            )

        self._each_row(align)
        return self._exchange(slot)

    # 3. dequant ----------------------------------------------------------------

    def dequant(self, gathered) -> None:
        """FP8 x E8M0 -> BF16 rows ``refs['embedded']`` [padded_rows, 6144]
        (column ``c`` in ``c * 256 ..``), the stock ``dequant_fp8_rows``."""
        spec, refs = self.spec, self.refs
        rows = spec.padded_rows
        group = 16
        lane = lax.broadcasted_iota(U32, (group, LANES), 1)
        block_shift = (lane // BLOCK) * 8
        low_half = lane < 64
        for c in range(COLUMNS):
            shard, i = divmod(c, spec.cols)
            rank = spec.rank_of_shard[shard]
            for g in range(rows // group):
                words = lax.bitcast_convert_type(
                    gathered[rank, pl.ds(i * rows + g * group, group), :], U32
                )
                scale_words = (
                    pltpu.roll(words, 64, axis=1)[:, 0:1],
                    pltpu.roll(words, 63, axis=1)[:, 0:1],
                )
                for tile in range(2):
                    lo = (words >> (16 * tile)) & 0xFF
                    hi = pltpu.roll((words >> (16 * tile + 8)) & 0xFF, 64, axis=1)
                    byte = jnp.where(low_half, lo, hi)
                    values = lax.bitcast_convert_type(
                        byte.astype(jnp.uint8), jnp.float8_e4m3fn
                    )
                    scale = (scale_words[tile] >> block_shift) & 0xFF
                    power = lax.bitcast_convert_type(scale << 23, F32)
                    out = jnp.where(
                        scale == INVALID_SCALE, 0.0, values.astype(F32) * power
                    )
                    cols = pl.ds(c * HEAD_DIM + tile * LANES, LANES)
                    refs["embedded"][pl.ds(g * group, group), cols] = out.astype(BF16)

    # 4./5. projection and injection ---------------------------------------------

    def inject(self, residual, keep) -> None:
        """The stock gate on ``residual`` [>= padded_rows, 20480] BF16 in
        place (the previous post's copies), from ``refs['kv']`` and the
        layer's ``q_weight`` / ``k_weight`` in ``refs['qk']``; ``keep`` SMEM
        [padded_rows] int32 (1: inject, 0: pass through)."""
        kv = self.refs["kv"]
        keep_rows = self._keep_rows(keep)
        for j in range(HC):
            self._inject_copy(residual, keep_rows, j, kv, j * HIDDEN, kv, HC * HIDDEN)

    def part_streams(self, w_hbm, s_hbm, wkv_refs):
        """``kv_chunked``: the wkv product as five :class:`dense.DenseStream`
        parts on one ring (``wkv_refs``: :attr:`EngramSpec.wkv_part`'s
        scratch) over column views of the layer's packed weight ``w_hbm`` /
        scales ``s_hbm``: the value columns first, then key 0 .. 3
        (``copy_parallel``: the key of this rank's copy, then the value)."""
        part = self.spec.wkv_part
        streams = []
        order = [HC, *range(HC)]
        if self.spec.copy_parallel:
            order = [self.copy, HC]
        for p in order:
            # pyrefly: ignore[bad-argument-type]  (also takes a Python int)
            columns = pl.ds(pl.multiple_of(p * HIDDEN, HIDDEN), HIDDEN)
            tiles = pl.ds(p * (HIDDEN // LANES), HIDDEN // LANES)
            streams.append(
                dense.DenseStream(
                    part, w_hbm.at[:, :, columns], s_hbm.at[:, tiles, :], wkv_refs
                )
            )
        return streams

    def project_inject(
        self, streams, layer, residual, keep, *, base=0, started=True, next_layer=None
    ):
        """``kv_chunked``: the projection and the gate part by part: the
        value into ``kv_value``, then for each copy its key into ``kv_key``
        and that copy's gate and update (:meth:`inject`'s math). ``streams``
        from :meth:`part_streams`, the value part's chunk 0 at ring position
        ``base``; ``started``: that part was issued
        (``streams[0].start(layer, base)``), e.g. behind the row gather. The
        LHS is quantized once and each part's freed slots issue the next
        part; with ``next_layer`` the last part issues that layer's value part.
        Returns the ring position of what it issued last (``base`` of the next
        call)."""
        refs = self.refs
        if not started:
            streams[0].start(layer, base)
        keep_rows = self._keep_rows(keep)

        def after(p):
            if p:
                self._inject_copy(
                    residual, keep_rows, p - 1, refs["kv_key"], 0, refs["kv_value"], 0
                )

        return self._project_parts(streams, layer, base, next_layer, after)

    @property
    def copy(self):
        """``copy_parallel``: the hc copy whose key this rank projects."""
        return self.rank // (self.spec.ranks // HC)

    def qk_copies(self, qk_hbm, sem):
        """The DMAs of the layer's gate weights ``qk_hbm`` [2 * HC, HIDDEN]
        into ``refs['qk']`` (``copy_parallel``: this rank's copy's rows, as
        copy 0's)."""
        qk = self.refs["qk"]
        if not self.spec.copy_parallel:
            return [pltpu.make_async_copy(qk_hbm, qk, sem)]
        return [
            pltpu.make_async_copy(
                qk_hbm.at[pl.ds(row + self.copy, 1)], qk.at[pl.ds(row, 1)], sem
            )
            for row in (0, HC)
        ]

    def project_inject_copies(
        self, streams, layer, residual, keep, slot, *, base=0, next_layer=None
    ):
        """``copy_parallel``: this rank's key, its copy's gate and the gates'
        all-gather (``slot``: the :class:`collectives.AllReduce` slot rule)
        around the value's projection, then every copy's update, in
        :meth:`inject`'s math. ``streams`` from :meth:`part_streams`, the key
        part started at ring position ``base``; with ``next_layer`` the last
        part issues that layer's key part. Returns the ring position of what
        it issued last."""
        refs, spec = self.refs, self.spec
        keep_rows = self._keep_rows(keep)
        gates = collectives.AllGather(
            spec.gate_spec,
            {k[5:]: v for k, v in refs.items() if k.startswith("gate_")},
            self.rank,
        )

        def after(p):
            if p == 0:
                gate = self._gate(
                    residual, keep_rows, self.copy, refs["kv_key"], 0, qk_row=0
                )
                gates.start(jnp.broadcast_to(gate, (spec.padded_rows, LANES)), slot)
                return
            gathered = gates.finish(slot)
            for j in range(HC):
                gate = gathered[j * (spec.ranks // HC), :, :]
                self._update(residual, gate[:, 0:1], j, refs["kv_value"], 0)

        outs = (refs["kv_key"], refs["kv_value"])
        return self._project_parts(streams, layer, base, next_layer, after, outs)

    def _project_parts(self, streams, layer, base, next_layer, after, outs=None):
        """The parts in order on one ring, part ``p`` at ring position
        ``base + p * chunks``, into ``outs[p]`` (default ``kv_value`` for the
        first, the value, and ``kv_key``); ``after(p)`` runs once part ``p``
        is done."""
        refs = self.refs
        chunks = self.spec.wkv_part.chunks
        for p, stream in enumerate(streams):
            if p + 1 < len(streams):
                chain = {"next_layer": layer, "next_stream": streams[p + 1]}
            elif next_layer is not None:
                chain = {"next_layer": next_layer, "next_stream": streams[0]}
            else:
                chain = {}
            out = refs["kv_value"] if p == 0 else refs["kv_key"]
            if outs is not None:
                out = outs[p]
            stream(
                refs["embedded"],
                layer,
                out,
                base=base + p * chunks,
                quantized=p > 0,
                **chain,
            )
            after(p)
        return base + len(streams) * chunks

    def _keep_rows(self, keep):
        """``[padded_rows, 1]`` FP32 keep flags from SMEM ``keep``."""
        rows = self.spec.padded_rows
        keep_v = self.refs["keep_v"]
        if rows <= LANES:
            for t in range(rows):
                keep_v[pl.ds(t, 1), :] = jnp.full((1, LANES), keep[t], I32).astype(F32)
        else:

            @pl.loop(0, rows)
            def _(t):
                keep_v[pl.ds(t, 1), :] = jnp.full((1, LANES), keep[t], I32).astype(F32)

        return keep_v[:, 0:1]

    def _inject_copy(self, residual, keep_rows, j, key_ref, key0, value_ref, value0):
        """Copy ``j``'s gate from its key (``key_ref`` columns ``key0 ..``) and
        update ``h + gate * value`` (``value_ref`` columns ``value0 ..``)."""
        gate = self._gate(residual, keep_rows, j, key_ref, key0)
        self._update(residual, gate, j, value_ref, value0)

    def _gate(self, residual, keep_rows, j, key_ref, key0, qk_row=None):
        """Copy ``j``'s gate [padded_rows, 1] from its weights at ``qk`` rows
        ``qk_row`` (default ``j``; with it ``j`` may be traced)."""
        spec, qk = self.spec, self.refs["qk"]
        qk_row = j if qk_row is None else qk_row
        rows = spec.padded_rows
        tiles = HIDDEN // LANES
        first = pl.multiple_of(j * HIDDEN, HIDDEN)
        dot = jnp.zeros((rows, LANES), F32)
        hsq = jnp.zeros((rows, LANES), F32)
        ksq = jnp.zeros((rows, LANES), F32)
        for k in range(tiles):
            cs = pl.ds(first + k * LANES, LANES)
            h = residual[pl.ds(0, rows), cs].astype(F32)
            key = key_ref[:, pl.ds(key0 + k * LANES, LANES)].astype(F32)
            q = qk[qk_row : qk_row + 1, pl.ds(k * LANES, LANES)]
            kw = qk[HC + qk_row : HC + qk_row + 1, pl.ds(k * LANES, LANES)]
            dot = dot + ((h * q) * kw) * key
            hsq = hsq + h * h
            ksq = ksq + key * key
        dot = jnp.sum(dot, axis=1, keepdims=True)
        hidden_mean = jnp.sum(hsq, axis=1, keepdims=True) / HIDDEN
        key_mean = jnp.sum(ksq, axis=1, keepdims=True) / HIDDEN
        dot = dot * lax.rsqrt(hidden_mean + spec.eps)
        dot = dot * (lax.rsqrt(key_mean + spec.eps) * np.float32(HIDDEN**-0.5))
        gate_input = jnp.sqrt(jnp.maximum(jnp.abs(dot), spec.clamp))
        return jax.nn.sigmoid(jnp.where(dot < 0, -gate_input, gate_input)) * keep_rows

    def _update(self, residual, gate, j, value_ref, value0) -> None:
        """``h + gate * value`` of copy ``j``."""
        rows = self.spec.padded_rows
        for k in range(HIDDEN // LANES):
            cs = pl.ds(j * HIDDEN + k * LANES, LANES)
            h = residual[pl.ds(0, rows), cs].astype(F32)
            value = value_ref[:, pl.ds(value0 + k * LANES, LANES)].astype(F32)
            residual[pl.ds(0, rows), cs] = (h + gate * value).astype(BF16)


# -- host-side helpers ------------------------------------------------------------


def resolve_prior(
    token_map,
    lookback,
    chunk_start,
    cache,
    block_table,
    block_size: int,
    sentinel: int = 129264,
):
    """Mapped ids of positions ``chunk_start - 1 - c`` (c = 0, 1, 2) per request,
    by the stock rule (``engram_hash``): the mapped lookback id where it is
    known (>= 0; the sentinel maps to DEAD), else the slot cache at the
    position's slot (clipped as the stock gather clips). ``lookback`` [R, 3]
    raw ids, ``cache`` [slots] int32 mapped ids, ``block_table`` [R, pages]."""
    lookback = jnp.asarray(lookback, I32)
    cols = jnp.arange(NGRAM - 1, dtype=I32)
    past = jnp.asarray(chunk_start, I32)[:, None] - 1 - cols
    mapped = jnp.where(
        lookback == sentinel,
        DEAD_ID,
        jnp.take(token_map, jnp.maximum(lookback, 0), mode="clip"),
    )
    if cache is None:
        return jnp.where(lookback >= 0, mapped, 2)
    logical = jnp.clip(past, 0, block_table.shape[1] * block_size - 1)
    requests = jnp.arange(lookback.shape[0])[:, None]
    blocks = block_table[requests, logical // block_size]
    slots = jnp.clip(blocks * block_size + logical % block_size, 0, cache.shape[0] - 1)
    return jnp.where(lookback >= 0, mapped, jnp.take(cache, slots, mode="clip"))


def _row_words(raw: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """FP8 bytes [rows, 256] uint8 and E8M0 bytes [rows, 8] uint8 -> the
    packed rows [rows, 66] uint32."""
    raw = np.asarray(raw, np.uint8)
    scales = np.asarray(scales, np.uint8)
    words = np.zeros((raw.shape[0], ROW_WORDS), np.uint32)
    quarter = HEAD_DIM // 4
    for k in range(4):
        words[:, :quarter] |= raw[:, k * quarter : (k + 1) * quarter].astype(
            np.uint32
        ) << (8 * k)
    for k in range(HEAD_DIM // BLOCK):
        words[:, quarter + k // 4] |= scales[:, k].astype(np.uint32) << (8 * (k % 4))
    return words


def pack_table_shard(raw: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """A shard's FP8 bytes [rows, 256] uint8 and E8M0 bytes [rows, 8] uint8 ->
    the packed ``[lines, 128]`` int32 table (one spare line for the last
    row's two-line window)."""
    words = _row_words(raw, scales)
    rows = words.shape[0]
    lines = -(-rows * ROW_WORDS // LANES) + 1
    flat = np.zeros(lines * LANES, np.uint32)
    flat[: rows * ROW_WORDS] = words.reshape(-1)
    return flat.view(np.int32).reshape(lines, LANES)


@dataclasses.dataclass(frozen=True)
class HostTableSpec:
    """Both Engram layers of a rank in pinned host memory: an int32
    ``[tiles, 1024]`` array whose (8, 128) tiles (4 KiB, contiguous, the unit
    a host DMA moves) hold 15 packed rows each, row ``r`` of layer ``l`` at
    words ``66 (r % 15)`` of tile ``bases[l] + r // 15``. Sized for the
    largest shard of each layer so every rank has the same shape."""

    layer_rows: tuple[int, ...]  # rows of each layer's largest shard

    @classmethod
    def of(cls, tables: HashTables, ranks: int) -> HostTableSpec:
        cols = COLUMNS // ranks
        return cls(
            tuple(
                max(tables.shard_rows(layer, r, cols) for r in range(ranks))
                for layer in range(LAYERS)
            )
        )

    @property
    def layer_tiles(self) -> tuple[int, ...]:
        return tuple(-(-rows // HOST_ROWS_PER_TILE) for rows in self.layer_rows)

    @property
    def bases(self) -> tuple[int, ...]:
        return tuple(int(b) for b in np.cumsum((0,) + self.layer_tiles[:-1]))

    @property
    def tiles(self) -> int:
        """Tiles of the array: a multiple of 8 (one array row block)."""
        return round_up(sum(self.layer_tiles), HOST_TILE_LINES)

    @property
    def shape(self) -> tuple[int, int]:
        # [tiles, 1024] holds tiles / 8 row blocks of 8 column tiles each.
        return (self.tiles, HOST_TILE_WORDS)

    def bytes(self) -> int:
        return self.tiles * HOST_TILE_WORDS * 4


def pack_host_tiles(raw: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Shard rows ([rows, 256] FP8 bytes, [rows, 8] E8M0, ``rows`` a multiple
    of 15 except in a shard's last chunk) -> their host tiles
    ``[ceil(rows / 15), 1024]`` int32 in tile word order."""
    return tiles_of_words(_row_words(raw, scales))


def tiles_of_words(words: np.ndarray) -> np.ndarray:
    """u32 table rows ``[rows, ROW_WORDS]`` -> host tiles ``[tiles,
    HOST_TILE_WORDS]`` of ``HOST_ROWS_PER_TILE`` rows each (zero-padded)."""
    rows = words.shape[0]
    tiles = -(-rows // HOST_ROWS_PER_TILE)
    padded = np.zeros((tiles * HOST_ROWS_PER_TILE, ROW_WORDS), np.uint32)
    padded[:rows] = words
    out = np.zeros((tiles, HOST_TILE_WORDS), np.uint32)
    out[:, : HOST_ROWS_PER_TILE * ROW_WORDS] = padded.reshape(tiles, -1)
    return out.view(np.int32)


def host_table(spec: HostTableSpec, device) -> jax.Array:
    """A zero ``spec.shape`` int32 array in ``device``'s pinned host memory
    (the source pages stay untouched: no second copy is ever resident)."""
    sharding = jax.sharding.SingleDeviceSharding(device, memory_kind="pinned_host")
    return jax.device_put(np.empty(spec.shape, np.int32), sharding)


def _tile_words(table: jax.Array) -> np.ndarray:
    """``table``'s pinned buffer as flat int32 words, tile after tile."""
    import ctypes

    if table.sharding.memory_kind != "pinned_host":
        raise ValueError("expected a pinned_host table (host_table)")
    words = math.prod(table.shape)
    pointer = ctypes.cast(table.unsafe_buffer_pointer(), ctypes.POINTER(ctypes.c_int32))
    return np.ctypeslib.as_array(pointer, shape=(words,))


def fill_host_layer(
    table: jax.Array,
    spec: HostTableSpec,
    layer: int,
    raw: np.ndarray,
    scales: np.ndarray,
    chunk_rows: int = HOST_ROWS_PER_TILE << 14,
) -> None:
    """Write one layer's shard (``raw`` [rows, 256] uint8 FP8 bytes and
    ``scales`` [rows, 8] uint8, e.g. views of the stock host tables) into
    ``table`` (:func:`host_table`) in chunks of ``chunk_rows`` rows, before
    any kernel reads it. The pinned buffer holds tiles in order (TPU tiled
    layout of [tiles, 1024] int32), checked by :func:`check_host_layout`."""
    if chunk_rows % HOST_ROWS_PER_TILE:
        raise ValueError(f"chunk_rows must be a multiple of {HOST_ROWS_PER_TILE}")
    rows = raw.shape[0]
    if rows > spec.layer_rows[layer]:
        raise ValueError(f"{rows} rows exceed the layer's {spec.layer_rows[layer]}")
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        _write_rows(
            table, spec, layer, start, _row_words(raw[start:stop], scales[start:stop])
        )


def _write_rows(table, spec: HostTableSpec, layer: int, first: int, words) -> None:
    """Packed rows ``words`` [n, 66] uint32 of ``layer`` from row ``first``
    (a multiple of 15) into ``table``'s tiles."""
    tiles = tiles_of_words(words)
    offset = (spec.bases[layer] + first // HOST_ROWS_PER_TILE) * HOST_TILE_WORDS
    _tile_words(table)[offset : offset + tiles.size] = tiles.reshape(-1)


def check_host_layout(device) -> None:
    """Raise unless a pinned host [8 k, 1024] int32 buffer holds its (8, 128)
    tiles contiguously in order (the layout :func:`fill_host_layer` writes)."""
    probe = host_table(HostTableSpec((HOST_ROWS_PER_TILE * 16,)), device)
    _tile_words(probe)[:] = np.arange(probe.size, dtype=np.int32)
    logical = np.asarray(probe)
    tiles = np.arange(probe.size, dtype=np.int32).reshape(-1, 8, HOST_TILE_LINES, LANES)
    if not np.array_equal(logical, tiles.transpose(0, 2, 1, 3).reshape(probe.shape)):
        raise RuntimeError(
            "pinned host arrays are not (8, 128)-tiled on this runtime: pack "
            "the host table through jax.device_put of its logical layout"
        )


def token_map_lines(vocab: int) -> int:
    """Rows of the packed map: 128 ids a row, whole sublane tiles (a kernel
    operand of another row count is relaid out by XLA at every call)."""
    return round_up(-(-vocab // LANES), 8)


def pack_token_map(token_map: np.ndarray) -> np.ndarray:
    """The compressed-vocab map as [lines, 128] (id ``i`` at row ``i // 128``,
    lane ``i % 128``; zeros past the vocab)."""
    token_map = np.asarray(token_map, np.int32)
    out = np.zeros(token_map_lines(token_map.shape[0]) * LANES, np.int32)
    out[: token_map.shape[0]] = token_map
    return out.reshape(-1, LANES)


def pack_qk(q_weight: np.ndarray, k_weight: np.ndarray) -> np.ndarray:
    """``q_weight`` and ``k_weight`` [4, 5120] (BF16 values) as FP32 [8, 5120]."""
    return np.concatenate(
        [np.asarray(q_weight, np.float32), np.asarray(k_weight, np.float32)]
    )


# -- standalone wrapper -------------------------------------------------------------


def engram_call(
    mesh, spec: EngramSpec, *, stages: str = "all", layer: int = 0, interpret=None
):
    """``f(iterations, ids, positions, row_request, chunk_start, prior, keep,
    consts, token_map, table, wkv_weight, wkv_scales, qk, residual)``: one
    Engram layer (``layer`` of the hash) per iteration on every rank.

    Replicated: the SMEM step inputs, ``token_map``, the wkv weight and
    scales (one layer of ``spec.wkv``), ``qk`` [8, 5120], ``residual``
    [padded_rows, 20480] BF16. Sharded over the mesh axis: ``consts``
    [ranks, 64] (:meth:`HashTables.rank_constants` with ``spec``'s
    ``shard_of_rank``) and the packed tables [ranks, lines, 128] (kernel rank
    ``k``'s the table of shard ``spec.shards[k]``). ``stages`` "all", "rows"
    (hash, gather, exchange and dequant only) or "wkv" (the projection only).
    Returns (residual, embedded rows, local rows) of every rank."""
    return _engram_call(mesh, spec, stages, layer, None, interpret)


def _engram_call(mesh, spec, stages, layer, host, interpret):
    (axis,) = mesh.axis_names
    scratch_shapes = dict(spec.scratch())
    if host is not None:
        scratch_shapes.update(spec.host_scratch())
    names = list(scratch_shapes)
    wkv = spec.wkv
    rows = spec.padded_rows

    def kernel(
        count_ref,
        ids,
        positions,
        row_request,
        chunk_start,
        prior,
        keep,
        consts,
        token_map,
        table,
        w_hbm,
        s_hbm,
        qk_hbm,
        res_in,
        res_out,
        emb_out,
        local_out,
        *rest,
    ):
        if host is not None:
            staging, *scratch = rest
        else:
            staging, scratch = None, rest
        refs = dict(zip(names, scratch))
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        engram = Engram(spec, refs, rank, host.bases if host is not None else (0, 0))
        wkv_refs = {k[4:]: v for k, v in refs.items() if k.startswith("wkv_")}
        chunked = spec.kv_chunked
        parts = engram.part_streams(w_hbm, s_hbm, wkv_refs) if chunked else []
        stream = dense.DenseStream(wkv, w_hbm, s_hbm, wkv_refs)
        qk_copies = engram.qk_copies(qk_hbm, refs["sem"].at[3])
        for copy in qk_copies:
            copy.start()
        for copy in qk_copies:
            copy.wait()
        # The residual comes from HBM into its VMEM output buffer (one copy).
        load = pltpu.make_async_copy(res_in, res_out, refs["sem"].at[3])
        load.start()
        load.wait()
        refs["embedded"][...] = jnp.zeros_like(refs["embedded"])
        for name in ("kv_value", "kv_key") if chunked else ("kv",):
            refs[name][...] = jnp.zeros_like(refs[name])
        part_span = len(parts) * spec.wkv_part.chunks  # ring positions of one step

        def part_base(n):
            return lax.rem(n * part_span, spec.wkv_part.slots)

        if stages in ("all", "wkv"):
            if chunked:
                parts[0].start(0, 0)
            else:
                stream.start(0, 0)

        @pl.loop(0, count_ref[0])
        def _(n):
            slot = lax.rem(n, 2)
            if stages in ("all", "rows"):
                engram.hash(
                    ids, positions, row_request, chunk_start, prior, consts, token_map
                )
                if host is None:
                    engram.start_gather(table.at[0], layer)
                    gathered = engram.gather(table.at[0], layer, slot)
                else:
                    engram.start_host_gather(table, staging)
                    gathered = engram.gather_host(table, staging, layer, slot)
                    engram.retire_host(table, staging, 1 - layer)
                engram.dequant(gathered)
            if spec.copy_parallel and stages == "all":
                engram.project_inject_copies(
                    parts, 0, res_out, keep, slot, base=part_base(n), next_layer=0
                )
            elif chunked and stages == "all":
                engram.project_inject(
                    parts, 0, res_out, keep, base=part_base(n), next_layer=0
                )
            elif chunked and stages == "wkv":
                engram._project_parts(parts, 0, part_base(n), 0, lambda p: None)
            elif stages in ("all", "wkv"):
                stream(
                    refs["embedded"],
                    0,
                    refs["kv"],
                    base=lax.rem(n * wkv.chunks, wkv.slots),
                    next_layer=0,
                    next_base=lax.rem((n + 1) * wkv.chunks, wkv.slots),
                )
            if stages == "all" and not chunked:
                engram.inject(res_out, keep)

        if stages in ("all", "wkv"):
            if chunked:
                parts[0].wait_started(0, part_base(count_ref[0]))
            else:
                stream.wait_started(0, lax.rem(count_ref[0] * wkv.chunks, wkv.slots))
        emb_out[...] = refs["embedded"][...]
        local_out[...] = refs["local_v"][...]

    vmem = pltpu.MemorySpace.VMEM
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    table_spec = pl.BlockSpec(memory_space=pl.HOST) if host is not None else hbm
    out_shape = [
        jax.ShapeDtypeStruct((rows, HC * HIDDEN), BF16),
        jax.ShapeDtypeStruct((rows, COLUMNS * HEAD_DIM), BF16),
        jax.ShapeDtypeStruct((spec.hash_rows, spec.lanes), I32),
    ]
    out_specs = [pl.BlockSpec(memory_space=vmem)] * 3
    if host is not None:
        out_shape.append(jax.ShapeDtypeStruct(spec.staging_shape, I32))
        out_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[smem] * 8 + [hbm, table_spec, hbm, hbm, hbm, hbm],
        out_specs=out_specs,
        scratch_shapes=[scratch_shapes[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_engram{'_host' if host is not None else ''}_{stages}",
    )

    def local(
        count,
        ids,
        positions,
        row_request,
        chunk_start,
        prior,
        keep,
        consts,
        token_map,
        table,
        w,
        s,
        qk,
        residual,
    ):
        outs = call(
            count,
            ids,
            positions,
            row_request,
            chunk_start,
            prior,
            keep,
            consts[0],
            token_map,
            table,
            w,
            s,
            qk,
            residual,
        )
        return tuple(o[None] for o in outs)

    rep = P()
    outs = 4 if host is not None else 3
    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(rep,) * 7 + (P(axis), rep, P(axis), rep, rep, rep, rep),
            out_specs=(P(axis),) * outs,
            check_vma=False,
        )
    )
