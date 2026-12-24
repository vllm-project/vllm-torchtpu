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
"""The GQA DSpark draft under attention DP2: each data group (ranks
``16 g .. 16 g + 15``, hosts ``2 g, 2 g + 1``) drafts its own requests with
the draft model sharded TP16 over its ranks, in one call for both groups.

Group rank ``i = rank % 16`` holds KV head ``i`` and its six query heads (no
KV replication: one ring slice per (layer, request)), MLP channels of TP32
shards ``rank`` and ``rank ^ 16`` (896, as two 512-padded halves), and the
vocabulary rows of TP32 shards ``i`` and ``i + 16`` (10240) for the LM head,
the embedding and the Markov ``w2``. Every reduction stays inside the group:
the host-local reduce-scatter, one cross-host exchange (``rank ^ 8``), the
host-local gather. Only the verify argmax reads all 32 ranks (the verify
logits arrive TP32 vocabulary-sharded).

The per-rank weights derive from the TP32 kernel shards
(``dspark.kernel_weight_shards``): :func:`dp2_rank_weights`.

Operands as :func:`dspark.make_fused_draft` with ``requests`` the total over
both groups (group ``g`` takes requests ``g R .. g R + R - 1``, ``R =
requests / 2``); each rank's ring cache holds every request's slot but a
rank reads and writes only its group's (KV head ``rank % 16``). Greedy only.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu

from vllm_torchtpu.megakernel.common import collectives32, pool_alias
from vllm_torchtpu.megakernel.kimi_k3.config import active as _config

from .decode_megakernel import _attention_scores, _dot, _phase, _phase_end, _phase_start
from .dspark import (
    CHUNK,
    FC_IN,
    MLP_PADDED,
    NEG,
    OUT_BONUS,
    OUT_COUNT,
    OUT_DRAFTS,
    OUT_MARGINS,
    OUT_TARGETS,
    RANKS,
    RING_FP8_SCALE_ROWS,
    RING_FP8_TILE_ROWS,
    RING_FP8_TILE_SLOTS,
    ROW_PACKED,
    ROWS,
    SEM_BCAST,
    SEM_GATHER,
    SEM_HOST,
    SEM_RS,
    SEM_TINY,
    SEMS_PER_SLOT,
    DraftConfig,
    _bf16,
    _f32,
    _grouped_sumsq,
    _merge_fp8_rows,
    _merge_fp8_scales,
    _ring_scale_vectors,
    _ring_tile_bf16,
    _rms_norm,
    _rope,
    _rope_rows,
    _rotation,
    _select_rows,
    pack,
    quantize_rows_fp8,
    ring_cache_dtype,
    ring_cache_rows,
    unpack,
)

GROUP = 16  # ranks per data group
HEADS = 6  # query heads per rank (one KV head)
SHARD_VOCAB = 5120  # TP32 vocabulary rows per shard
VOCAB = 2 * SHARD_VOCAB  # vocabulary rows per rank: TP32 shards i and i + 16
LM_CHUNK = 256  # LM head columns per chunk (the MLP quarter buffers)
LM_CHUNKS = VOCAB // LM_CHUNK  # 40
LM_CHUNK_PIECES = 2  # row pieces an LM head chunk is copied in at draft_lm_chunk_piece_shapes (one semaphore)
FC_PIECE = 1792  # fc rows staged at a time: 5 per TP32 quarter, each inside one aux layer (7168 = 4 pieces)
MLP_QUARTER = MLP_PADDED // 2  # 256 MLP channels per step (two per 512-padded TP32 half)
SLAB_COMMIT_ROWS = 16  # ring rows a slab commit copy writes: one BF16 (16, 128) tile
DEEP_RING_BUFFERS = 4  # ring slices in flight at draft_deep_ring_shapes (else 2)
LENT_W2T_DOWN = 5  # down chunks the raw w2t buffer lends (draft_lent_projection_shapes), with one o chunk
LENT_LOGITS_O = 4  # o chunks the raw logits buffer lends (draft_lent_projection_shapes)
ARGMAX_FIELDS = 8  # rows of a verify argmax packet sent as field rows (draft_field_row_argmax_shapes): one int32 tile
# The verify LM head in the draft (verify_lm_head_draft_shapes) sums as the verify's XLA dot does: each output's
# contraction parts of VERIFY_LM_PART rows accumulate on the MXU, and the parts add to zero in order in FP32.
VERIFY_LM_PART = 1024
VERIFY_LM_COLUMNS = 1024  # vocabulary columns a step: whole 256-column tiles on each MXU, each with the whole part
VERIFY_LM_ROWS = 256  # verify rows a dot (at most): each weight chunk pushed into the MXUs once
VERIFY_LM_SLOTS = 5  # [VERIFY_LM_PART, VERIFY_LM_COLUMNS] weight chunks, in the raw w2t buffer (idle until the fc)
# The host peers (rank ^ offset) a reduction's host gather sends this rank's chunk to at draft_chip_gather_shapes, one
# core of each other chip of the host, each relaying it to its sibling: the same core (2, 4, 6) or the other (3, 5, 7).
CHIP_GATHER_PEERS = (3, 5, 7)
COPY_PARTS = 4  # row-range DMAs of a split weight copy (draft_split_copy_shapes)
MLP_RING_SLOTS = 2  # quarter slots of each MLP gate/up weight at draft_mlp_ring_shapes (else 1)
MLP_DEEP_RING_SLOTS = 3  # the same at draft_mlp_deep_ring_shapes
LM_DOWN_SLOTS = 4  # LM head chunk slots a whole down buffer holds at draft_lm_ring_shapes ([1024, 7168] = 4 chunks)
LM_DOT_GROUP = 2  # LM head chunks waited before their dots at draft_grouped_lm_dot_shapes (one per MXU)
PAIR_LM_SEND_SLOTS = 2  # staging slots of the twin's logits on their way out at draft_pair_lm_split_shapes

VMEM_NAMES = (
    "ln1", "ln2", "qnorm", "kvnorm", "hidden_norm", "final_norm", "mask_embed",
    "rot_q", "rot_kv", "head_ones", "kv_ones", "head_select", "head_place",
)
HBM_NAMES = ("q", "kv", "o", "gate", "up", "down", "fc", "lm_head", "w2t", "w1", "embed", "rope")
WEIGHT_NAMES = VMEM_NAMES + HBM_NAMES
SMALL_NAMES = ("positions", "previous") + VMEM_NAMES


def _pack_row_pairs(value_bf16):
    """BF16 ``[rows, width]`` (even rows) -> FP32 ``[rows / 2, width]`` words, each holding a row pair's BF16
    values: the native BF16 tiling reinterpreted, so no relayout (:func:`dspark.pack` reshapes rows into
    128-lane rows first)."""
    return jax.lax.bitcast_convert_type(tpu.bitcast(value_bf16, jnp.uint32), jnp.float32)


def _unpack_row_pairs(words):
    """Inverse of :func:`_pack_row_pairs`, returned as FP32 ``[2 * rows, width]``."""
    return _f32(tpu.bitcast(jax.lax.bitcast_convert_type(words, jnp.uint32), jnp.bfloat16))


def _reduction_parts(rows):
    """``split_reductions``' two row parts of ``rows`` group rows, ``(first, count)`` each, in whole row-pair word
    tiles (16 rows): halves where those are whole tiles, else the larger part first (48 rows: 32, then 16)."""
    first = -(-rows // 32) * 16
    return (0, first), (first, rows - first)


def _lanes_to_rows(columns, count):
    """``columns [n <= 128, 128]`` -> its first ``count`` lanes as rows ``[count, 128]`` (lane ``r`` row ``r``)."""
    return jnp.pad(columns, ((0, 128 - columns.shape[0]), (0, 0))).T[:count]


def _rows_to_lanes(rows, count):
    """Inverse of :func:`_lanes_to_rows`: ``rows [k, 128]`` -> ``[count, 128]``, row ``r`` lane ``r``."""
    return jnp.pad(rows, ((0, 128 - rows.shape[0]), (0, 0))).T[:count]


def fc_aux_pieces(local_host: int, hidden: int) -> list[tuple[int, int]]:
    """(aux layer, first column) of the ``FC_PIECE`` aux columns of its DP group's rows that each fc piece of a rank
    on local host ``local_host`` contracts, in stream order: its TP32 quarters ``2 local_host`` and ``2 local_host +
    1``, each piece inside one aux layer."""
    return [divmod((2 * local_host + k) * FC_IN + piece * FC_PIECE, hidden)
            for k in range(2) for piece in range(FC_IN // FC_PIECE)]


def aux_reads(hidden: int) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Per local host, the (aux layer, first column, columns) spans of its DP group's aux rows that its ranks read
    (:func:`fc_aux_pieces`, adjacent pieces merged): all a verify's aux output must hold for this draft
    (``decode_megakernel.stack``'s ``aux_reads``)."""
    reads = []
    for local_host in range(2):
        spans: list[tuple[int, int, int]] = []
        for layer, lo in fc_aux_pieces(local_host, hidden):
            if spans and spans[-1][0] == layer and spans[-1][1] + spans[-1][2] == lo:
                spans[-1] = (layer, spans[-1][1], spans[-1][2] + FC_PIECE)
            else:
                spans.append((layer, lo, FC_PIECE))
        reads.append(tuple(spans))
    return tuple(reads)


# --------------------------------------------------------------------------
# Weights from the TP32 kernel shards


def _blocks(value, order):
    """``value [..., 8 * CHUNK]`` with its 896-column blocks in ``order``."""
    return np.concatenate([value[..., b * CHUNK:(b + 1) * CHUNK] for b in order], axis=-1)


SHARED_NAMES = ("lm_head", "embed", "mask_embed")  # a shared-head draft's, from the target (``twin_vocab``)


def dp2_rank_weights(c: DraftConfig, read: Callable[[int, str], np.ndarray], rank: int,
                     skip: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Rank ``rank``'s DP2 kernel weights; ``read(source, name)`` is TP32 rank
    ``source``'s shard of ``name`` (``dspark.kernel_weight_shards`` layout,
    without the rank axis). ``lm_head``/``embed`` (a shared head: the
    target's, in the decoder's vocabulary layout) are read the same way unless in ``skip``."""
    import ml_dtypes

    bf16 = ml_dtypes.bfloat16
    i, lane, local_host = rank % GROUP, rank % 8, (rank // 8) % 2
    twin = rank ^ GROUP
    a, b = 2 * i, 2 * i + 1  # the TP32 ranks holding KV head i (query heads 3a .. 3a + 5)
    w: dict[str, np.ndarray] = {}
    w["q"] = np.concatenate((read(a, "q"), read(b, "q")), axis=-1)  # [layers, 7168, 384]
    w["kv"] = read(a, "kv")  # [layers, 7168, 128]

    def relane(value, source):  # TP32 source's chunk permutation -> this rank's
        return _blocks(value, [lane ^ k ^ (source % 8) for k in range(8)])

    w["o"] = np.concatenate((relane(read(a, "o"), a), relane(read(b, "o"), b)), axis=1)  # [layers, 384, 7168]
    w["gate"] = np.concatenate((read(rank, "gate"), read(twin, "gate")), axis=-1)  # [layers, 7168, 1024]
    w["up"] = np.concatenate((read(rank, "up"), read(twin, "up")), axis=-1)
    w["down"] = np.concatenate((read(rank, "down"), read(twin, "down")), axis=1)  # [layers, 1024, 7168] (same lane)
    # fc: this host of the group contracts TP32 quarters 2 lh and 2 lh + 1 for chunk ``lane``.
    w["fc"] = np.stack([read(8 * (2 * local_host + k) + lane, "fc") for k in range(2)])  # [2, 8960, 896]
    if "lm_head" not in skip:
        w["lm_head"] = np.concatenate((read(i, "lm_head"), read(i + GROUP, "lm_head")), axis=-1)  # [7168, 10240]
    if "embed" not in skip:
        w["embed"] = np.concatenate((read(i, "embed"), read(i + GROUP, "embed")), axis=0)  # [10240, 7168]
    w["w2t"] = np.concatenate((read(i, "w2t"), read(i + GROUP, "w2t")), axis=-1)  # [256, 10240]
    for name in ("ln1", "ln2", "kvnorm", "hidden_norm", "final_norm", "mask_embed", "rot_kv", "kv_ones", "w1", "rope"):
        if name not in skip:
            w[name] = read(rank, name)
    qnorm = read(rank, "qnorm")  # [layers, 1, 192]: the head norm tiled 3x
    w["qnorm"] = np.concatenate((qnorm, qnorm), axis=-1)
    rotation = _rotation(c.head_dim)
    w["rot_q"] = np.kron(np.eye(HEADS, dtype=np.float32), rotation).astype(bf16)
    w["head_ones"] = np.kron(np.eye(HEADS, dtype=np.float32), np.ones((c.head_dim, c.head_dim), np.float32)).astype(bf16)
    select = np.zeros((HEADS, HEADS * c.head_dim, 2 * c.head_dim), np.float32)
    place = np.zeros((HEADS, 2 * c.head_dim, HEADS * c.head_dim), np.float32)
    for head in range(HEADS):
        for d in range(c.head_dim):
            select[head, head * c.head_dim + d, d] = 1.0
            place[head, c.head_dim + d, head * c.head_dim + d] = 1.0
    w["head_select"] = select.astype(bf16)
    w["head_place"] = place.astype(bf16)
    return {name: np.ascontiguousarray(w[name]) for name in WEIGHT_NAMES if name not in skip}


def twin_vocab(own, axis: int, axis_name: str = "tp"):
    """(inside a shard_map) This rank's TP32 vocabulary shard ``own`` -> the DP2 rank's two shards (``i``, ``i +
    16``) concatenated on ``axis``, the other from the twin ``rank ^ 16``."""
    other = jax.lax.ppermute(own, axis_name, [(r, r ^ GROUP) for r in range(RANKS)])
    low_first = jax.lax.axis_index(axis_name) < GROUP
    return jnp.where(low_first, jnp.concatenate((own, other), axis=axis), jnp.concatenate((other, own), axis=axis))


def ring_to_dp2(cache, axis_name: str = "tp"):
    """(inside a shard_map) A TP32-layout ring (rank r holds KV head r // 2) -> the DP2 layout (rank r holds KV head
    r % 16) for either group: rank i takes TP32 rank 2 i's, rank 16 + i rank 2 i + 1's."""
    return jax.lax.ppermute(cache, axis_name, [(2 * i + g, GROUP * g + i) for i in range(GROUP) for g in range(2)])


# --------------------------------------------------------------------------
# The kernel

SLAB_TILE_ROWS = 16  # rows of a new-row slab at draft_slab_tile_shapes (whole BF16 tiles, at least a block)
STATE_COMMIT_SPAN = 3  # KDA layers in one piece of an accepted row's recurrent state (_StateCommit; 69 = 3 x 23)


class _StateCommit:
    """(inside the draft kernel) A batched verify's accepted rows' recurrent KDA states copied into their bank
    slots in place (``paged._commit_selected_rows_pipelined``'s bytes), staged in VMEM ``views`` ``[slots,
    *piece]``: row ``i`` takes ``states[sources[i]]`` to ``bank[targets[i]]``, ``STATE_COMMIT_SPAN`` layers a
    piece. Rows whose target is a null slot (``target % null_period == 0``) are skipped: ``start`` lists the
    live rows, and the pieces of the listed rows go through the slots in turn (one DMA descriptor and semaphore
    pair indexed by the slot, so the code does not grow with the slot count). ``pump`` moves the ring on by
    whatever copies have landed and never waits; ``pump_until`` pumps while the kernel waits for a DMA;
    ``drain`` waits for the rest. Live targets are distinct (each request's own group-local slot,
    ``DecodeOps._finish_verify``), so writes need no order. Counters (SMEM, :data:`COUNTERS` words then the
    live rows): pieces read, written and retired, whether the pool was handed back (``release``/``finish``),
    the pieces to move, then each stage's (listed row, piece of the row, slot) cursor, advanced a piece at a
    time so the scalar unit never divides. ``start`` writes them all, so it runs before any other method."""

    READ, WRITE, RETIRE, RELEASED, TOTAL = range(5)
    CURSORS = 5  # stage k's (listed row, piece of the row, slot) at CURSORS + 3 k (read, write, retire)
    COUNTERS = CURSORS + 3 * 3

    def __init__(self, scalars, offset, rows, bank, states, views, semaphores, counters, null_period):
        self.scalars, self.offset, self.rows = scalars, offset, rows
        self.bank, self.states, self.views = bank, states, views
        self.semaphores, self.counters, self.null_period = semaphores, counters, null_period
        self.span = STATE_COMMIT_SPAN
        self.pieces = bank.shape[1] // self.span
        self.slots = views.shape[0]
        self.units = math.prod(views.shape[1:]) * bank.dtype.itemsize // 32  # DMA counters: 32-byte units

    @staticmethod
    def piece_bytes(bank):
        return STATE_COMMIT_SPAN * math.prod(bank.shape[2:]) * bank.dtype.itemsize

    @staticmethod
    def counter_words(rows):
        return _StateCommit.COUNTERS + rows

    @staticmethod
    def pool_views(pool, bank):
        """``pool`` (raw VMEM ``[bytes / 128, 128]`` uint8) as the ``[slots, *piece]`` of ``bank``'s pieces."""
        size = _StateCommit.piece_bytes(bank)
        slots = pool.shape[0] * 128 // size
        return pool_alias.view(pool.at[pl.ds(0, slots * size // 128)], (slots, 1, STATE_COMMIT_SPAN, *bank.shape[2:]),
                               bank.dtype)

    def start(self):
        counters = self.counters
        for index in range(self.COUNTERS):
            counters[index] = 0

        def list_row(row, listed):
            counters[self.COUNTERS + listed] = row
            if self.null_period is None:
                return listed + 1
            return listed + (self.scalars[self.offset + row] % self.null_period != 0).astype(jnp.int32)

        counters[self.TOTAL] = jax.lax.fori_loop(0, self.rows, list_row, 0) * self.pieces

    def release(self, reuse):
        """Once every piece is retired, ``reuse()`` (start the copy that takes the pool back), once."""
        @pl.when((self.counters[self.RETIRE] == self.counters[self.TOTAL]) & (self.counters[self.RELEASED] == 0))
        def released():
            reuse()
            self.counters[self.RELEASED] = 1

    def finish(self, reuse):
        """``drain``, then ``release``."""
        self.drain()
        self.release(reuse)

    def _slot(self, stage):
        return self.counters[self.CURSORS + 3 * stage + 2]

    def _copy(self, stage, reading):
        """The copy of the piece at ``stage``'s cursor: its read (state to slot) or its write (slot to bank)."""
        cursor = self.CURSORS + 3 * stage
        row = self.counters[self.COUNTERS + self.counters[cursor]]
        layers = pl.ds(self.counters[cursor + 1] * self.span, self.span)
        slot = self.counters[cursor + 2]
        if reading:
            source = self.scalars[self.offset + self.rows + row]
            return tpu.make_async_copy(self.states.at[pl.ds(source, 1), layers], self.views.at[slot],
                                       self.semaphores.at[0, slot])
        target = self.scalars[self.offset + row]
        return tpu.make_async_copy(self.views.at[slot], self.bank.at[pl.ds(target, 1), layers],
                                   self.semaphores.at[1, slot])

    def _advance(self, stage):
        counters, cursor = self.counters, self.CURSORS + 3 * stage
        piece = counters[cursor + 1] + 1
        wrap = piece == self.pieces
        counters[cursor] = counters[cursor] + wrap.astype(jnp.int32)
        counters[cursor + 1] = jnp.where(wrap, 0, piece)
        slot = counters[cursor + 2] + 1
        counters[cursor + 2] = jnp.where(slot == self.slots, 0, slot)
        counters[stage] = counters[stage] + 1

    def _landed(self, stage, kind):
        return pl.semaphore_read(self.semaphores.at[kind, self._slot(stage)]) >= self.units

    def _read(self):
        self._copy(self.READ, True).start()
        self._advance(self.READ)

    def _write(self):
        self._copy(self.WRITE, True).wait()
        self._copy(self.WRITE, False).start()
        self._advance(self.WRITE)

    def _retire(self):
        self._copy(self.RETIRE, False).wait()
        self._advance(self.RETIRE)

    def _while(self, ready, step):
        jax.lax.while_loop(lambda _: ready(), lambda spins: (step(), spins + 1)[1], 0)

    def pump(self):
        """Retire every landed write, write every landed read, then read into every free slot."""
        counters = self.counters
        self._while(lambda: (counters[self.RETIRE] < counters[self.WRITE]) & self._landed(self.RETIRE, 1),
                    self._retire)
        self._while(lambda: (counters[self.WRITE] < counters[self.READ]) & self._landed(self.WRITE, 0), self._write)
        self._while(lambda: (counters[self.READ] < counters[self.TOTAL])
                    & (counters[self.READ] - counters[self.RETIRE] < self.slots), self._read)

    def pump_until(self, semaphore, units):
        """Pump until ``semaphore`` counts ``units`` (a DMA the kernel is about to wait for has landed) or the
        commit is done; the caller still waits on the DMA."""
        jax.lax.while_loop(
            lambda _: ((self.counters[self.RETIRE] < self.counters[self.TOTAL])
                       & (pl.semaphore_read(semaphore) < units)),
            lambda spins: (self.pump(), spins + 1)[1], 0)

    def drain(self):
        def step(_):
            counters = self.counters
            read, written, retired = counters[self.READ], counters[self.WRITE], counters[self.RETIRE]
            free = (read < counters[self.TOTAL]) & (read - retired < self.slots)
            pl.when(free)(self._read)
            pl.when(~free & (written < read))(self._write)
            pl.when(~free & (written == read) & (retired < written))(self._retire)
            return counters[self.RETIRE]

        jax.lax.while_loop(lambda retired: retired < self.counters[self.TOTAL], step, self.counters[self.RETIRE])


class _ChipGather:
    """One row half of a reduction's host gather by chip (draft_chip_gather_shapes): this rank's chunk (the slot
    ``slot_of(lane)``) goes to one core of each other chip of the host (``CHIP_GATHER_PEERS``) and to the sibling
    core, and each chunk received from another chip is relayed to the sibling as it lands. Every chunk lands in the
    slot the direct gather's seven copies fill, each crossing a chip-to-chip link once, not twice. Semaphore ``base +
    o`` carries the chunk ``o`` lanes away, as in the direct gather; ``remote(src, dst, index, offset)`` is the copy
    to ``rank ^ offset``. ``landed(index, slot)``, if given, runs before each wait for the chunk into ``slot`` on
    semaphore ``index`` (the state commit pumps there)."""

    def __init__(self, remote, slot_of, lane, base, landed=None):
        own = slot_of(lane)
        self.direct = [remote(own, own, base + o, o) for o in CHIP_GATHER_PEERS]
        self.sibling = remote(own, own, base + 1, 1)
        # The sibling's slot for chunk lane ^ o is o ^ 1 lanes from it.
        self.relays = [remote(slot_of(lane ^ o), slot_of(lane ^ o), base + (o ^ 1), 1) for o in CHIP_GATHER_PEERS]
        self.landed = (lambda offset: landed(base + offset, slot_of(lane ^ offset))) if landed else (lambda _: None)

    def start(self):
        for item in (*self.direct, self.sibling):
            item.start()

    def relay(self):
        """Relay each other chip's chunk to the sibling once it has landed."""
        for o, item, relay in zip(CHIP_GATHER_PEERS, self.direct, self.relays, strict=True):
            self.landed(o)
            item.wait_recv()
            relay.start()

    def wait(self):
        """After :meth:`relay`: every copy sent and every chunk landed."""
        for item in self.direct:
            item.wait_send()
        self.landed(1)
        self.sibling.wait()
        for o, relay in zip(CHIP_GATHER_PEERS, self.relays, strict=True):
            self.landed(o ^ 1)  # the sibling's relay of chunk lane ^ o ^ 1
            relay.wait()


class _CopyGroup:
    """Copies started and waited together; ``in_fc`` (each copy's flag) picks a part to start."""

    def __init__(self, items):
        self.items = items

    def start(self, in_fc=None):
        for item, flag in self.items:
            if in_fc is None or flag == in_fc:
                item.start()

    def wait(self):
        for item, _ in self.items:
            item.wait()


def _lent_slot_counts():
    """(o, down) chunk slots of ``o_buf``/``down_buf`` at ``lent_projections``: the eight of each weight less the
    raw w2t buffer's (``LENT_W2T_DOWN`` down, one o), the raw logits buffer's (``LENT_LOGITS_O`` o) and
    ``a_buf``'s (one down, two o)."""
    return 8 - 1 - LENT_LOGITS_O - 2, 8 - LENT_W2T_DOWN - 1


def _verify_lm_argmax(rows, lm_head, slots, sums, best, ident, second, semaphore):
    """(inside the draft kernel) Each verify row's local argmax over this rank's TP32 vocabulary shard of the target's
    LM head (the first maximum), its maximum and the largest other logit, into ``best``/``ident``/``second`` (``[TT,
    128]``, every lane the row's): ``rows [TT, hidden]`` BF16 in VMEM, ``lm_head [hidden, 5120]`` in HBM. The logits
    are the verify's XLA dot's: ``VERIFY_LM_COLUMNS`` columns a step, each contraction part's dot added in FP32 to the
    step's zeroed ``sums [TT, VERIFY_LM_COLUMNS]``, the parts in order. The weight streams through ``slots``
    (``VERIFY_LM_SLOTS`` chunks of a part and a step) on DMA semaphores ``semaphore(2 ..)``. The same maxima, ids and
    runner-ups as the whole row's reductions, the logits being the same."""
    TT, hidden = rows.shape
    parts, tiles = hidden // VERIFY_LM_PART, SHARD_VOCAB // VERIFY_LM_COLUMNS
    if parts * VERIFY_LM_PART != hidden or tiles * VERIFY_LM_COLUMNS != SHARD_VOCAB:
        raise ValueError("the verify LM head takes whole contraction parts and column steps")
    if TT > VERIFY_LM_ROWS:
        raise ValueError("the verify LM head projects at most VERIFY_LM_ROWS rows a dot")
    steps = tiles * parts

    def chunk(step):
        return slots.at[pl.ds(pl.multiple_of((step % VERIFY_LM_SLOTS) * VERIFY_LM_PART, VERIFY_LM_PART),
                              VERIFY_LM_PART)]

    def weight_copy(step):
        tile, k = step // parts, step % parts
        return tpu.make_async_copy(
            lm_head.at[pl.ds(pl.multiple_of(k * VERIFY_LM_PART, VERIFY_LM_PART), VERIFY_LM_PART),
                       pl.ds(pl.multiple_of(tile * VERIFY_LM_COLUMNS, VERIFY_LM_COLUMNS), VERIFY_LM_COLUMNS)],
            chunk(step),
            semaphore(2 + step % VERIFY_LM_SLOTS),
        )

    for step in range(VERIFY_LM_SLOTS - 1):
        weight_copy(step).start()

    @pl.loop(0, tiles)
    def column_step(tile):
        sums[...] = jnp.zeros(sums.shape, jnp.float32)

        # A loop, not unrolled parts: unrolled, the parts' sums would chain on the MXU (one sum, another order).
        @pl.loop(0, parts)
        def add_part(k):
            step = tile * parts + k

            @pl.when(step + VERIFY_LM_SLOTS - 1 < steps)
            def prefetch():
                weight_copy(step + VERIFY_LM_SLOTS - 1).start()

            weight_copy(step).wait()
            sums[...] += jnp.dot(
                rows[:, pl.ds(pl.multiple_of(k * VERIFY_LM_PART, VERIFY_LM_PART), VERIFY_LM_PART)],
                chunk(step)[...],
                preferred_element_type=jnp.float32,
            )

        # The running reduction over the column steps: an earlier step keeps a tie (the lowest id wins).
        column = jax.lax.broadcasted_iota(jnp.int32, (TT, VERIFY_LM_COLUMNS), 1)
        logits = sums[...]
        step_best = jnp.max(logits, axis=1, keepdims=True)
        step_id = jnp.min(jnp.where(logits == step_best, column, VERIFY_LM_COLUMNS), axis=1, keepdims=True)
        step_second = jnp.max(jnp.where(column == step_id, NEG, logits), axis=1, keepdims=True)
        last_best, last_id, last_second = best[:, 0:1], ident[:, 0:1], second[:, 0:1]
        first, better = tile == 0, step_best > last_best
        new_best = jnp.where(first | better, step_best, last_best)
        new_id = jnp.where(first | better, step_id + tile * VERIFY_LM_COLUMNS, last_id)
        new_second = jnp.where(first, step_second, jnp.where(better, jnp.maximum(last_best, step_second),
                                                             jnp.maximum(last_second, step_best)))
        for ref, value in ((best, new_best), (ident, new_id), (second, new_second)):
            ref[...] = jnp.broadcast_to(value, (TT, 128))


def _make_body(c: DraftConfig, block: int, eps: float, total: int, slab_outputs: bool = False,
               whole_projections: bool = False, eager_mlp_refills: bool = False, double_fc: bool = False,
               commit_rows: int = 0, null_period: int | None = None, row_pair_wires: bool = False,
               batched_head_dots: bool = False, new_row_tiles: bool = False, ring_buffers: int = 2,
               late_anchor_sends: bool = False, double_embed_fetch: bool = False, paired_visits: bool = False,
               field_rows: bool = False, lent_projections: bool = False, ring_in_place: bool = False,
               split_reductions: bool = False, split_attention: bool = False, slab_height: int = 128,
               chip_gather: bool = False, lm_q_buffer: bool = False, early_lm_chunks: bool = False,
               lm_down_buffer: bool = False, lm_chunk_pieces: bool = False,
               fc_anchor_sends: bool = False, copies_before_barrier: bool = False, one_hop_fc: bool = False,
               two_hop_reductions: bool = False, late_slot0_bias: bool = False, split_copies: bool = False,
               fc_first: bool = False, mlp_slots: int = 1, lm_ring: bool = False, early_weights: bool = False,
               mlp_lead: bool = False, paired_mlp_dots: bool = False, grouped_lm_dots: bool = False,
               projection_dots_first: bool = False, scores_first: bool = False, fc_partial_in_stage: bool = False,
               pair_lm: bool = False, fp8: bool = False,
               verify_row_runs: tuple = (), lent_mlp_quarters: bool = False):
    """``slab_outputs``: the third output is the group's new-row slabs ``[R, layers, 2, slab_height, 2 head_dim]``
    (:func:`_commit_slabs` writes them), not the ring cache. ``whole_projections``: ``o_buf`` and ``down_buf``
    hold a layer's whole weight, fetched a layer ahead, not its first 896-column chunk. ``eager_mlp_refills``:
    each MLP gate quarter's buffer is refilled right after its matmul, not after the up quarter's. ``double_fc``:
    ``a_buf`` and ``aux_ref`` hold two fc pieces (with ``lent_projections`` the second in the down slots and the
    logits buffer), each piece's copies started before the previous piece's matmul.
    ``commit_rows``: the kernel also commits that many accepted rows' recurrent KDA states (:class:`_StateCommit`,
    operands after the ring cache, rows after the scalars) through ``w2t_buf``'s VMEM, which takes the Markov
    ``w2t`` only after the last layer (the slot-0 bias moves from layer 0 to the Markov sampling).
    ``row_pair_wires``: the reductions' BF16 partials travel as FP32 words pairing rows (:func:`_pack_row_pairs`,
    ``[T / 2, 896]``), not lanes (:func:`dspark.pack`, ``[T * 896 / 256, 128]``). ``batched_head_dots``: a
    layer's head selections (``head_select``) and placements (``head_place``) are one dot per head over the
    group's rows (the last two scratch refs, ``[HEADS, T, 128]`` FP32), not 4-row dots in every visit.
    ``new_row_tiles`` (with ``slab_outputs`` or ``ring_in_place``): a visit writes its new rows into the ring and
    returns them by the ``SLAB_COMMIT_ROWS``-row tiles holding them, not whole slabs.
    ``ring_buffers``: the ring slices streamed ahead (above 2, a multiple dividing the group's requests).
    ``late_anchor_sends``: an anchor row's owner waits for its sends to the group at the end, not before
    fetching its next owned row. ``double_embed_fetch``: ``embed_blk`` holds two rows' blocks, the next owned
    row's fetch started before the current row is sent. ``paired_visits`` (with ``ring_buffers`` above 2): a
    pair of requests' visits wait for both slices, then attend both, then send both, so the two attentions'
    dependency chains interleave. ``field_rows``: the verify argmax packets travel as ``ARGMAX_FIELDS`` field
    rows with the group's rows on lanes (``[ARGMAX_FIELDS, 128]``), not a 128-lane row a verify row (``[T,
    128]``, three lanes used). ``lent_projections``: a layer's whole o and down weights sit in ``[rows, 896]``
    chunk slots (:func:`_lent_slot_counts`), fetched a layer ahead: ``o_buf``/``down_buf``'s own slots, the raw
    ``w2t_buf`` (which takes the Markov ``w2t`` only after the last layer, the slot-0 bias moving to the Markov
    sampling), the raw ``logits_vmem`` (idle between the acceptance and the LM head) and ``a_buf`` (after the
    fc stream). ``ring_in_place`` (with ``new_row_tiles``): the new-row tiles go straight to their rows of the
    ring cache operand, written in place (as ``commit_rows``' bank), and the kernel has no third output.
    ``split_reductions`` (with ``row_pair_wires``): a reduction's cross-host exchange and host gather run by row
    halves (two row parts, :func:`_reduction_parts`), each on its own semaphore slot, so one part's exchange flies
    under the other's wires.
    ``split_attention`` (with ``split_reductions``, ``batched_head_dots`` and whole or lent projections): a layer
    attends the first half of the requests, projects their rows through o and sends that row half's partials,
    then attends the second half, so the first half's reduce-scatter flies under the second half's visits.
    ``slab_height``: the rows of the aligned slab that carries a request's new rows out (two slabs hold its first
    and last). ``chip_gather`` (with ``split_reductions``): each row half's host gather runs by chip
    (:class:`_ChipGather`), not as seven direct copies. ``lm_q_buffer``: the LM head streams its chunks through three
    buffers, the third a view of ``q_buf`` (idle after the last layer's queries), not two. ``early_lm_chunks``: the
    LM head's first chunks start in the last layer, each once its buffer's last read (the last q, gate and up
    products) is done, so they stream under the down projection and reduction. ``lm_down_buffer`` (with
    ``lent_projections``, ``lm_q_buffer`` and ``early_lm_chunks``): a fourth buffer, ``down_buf`` viewed as one chunk
    (idle once the last layer's down chunks are read), its chunk started before the last down reduction.
    ``lm_chunk_pieces``: each LM head chunk is copied as ``LM_CHUNK_PIECES`` row pieces on its semaphore, not one.
    ``fc_anchor_sends`` (with ``late_anchor_sends``, without ``double_embed_fetch``): an anchor row's owner
    sends it from inside the fc stream, while an fc piece's copy flies, and fetches its next owned row's block once
    the row is read, not every owned row before the fc stream's copies start. ``copies_before_barrier``: the
    prologue's local copies (small weights, verify logits, first ring slices, state commit) start before the entry
    barrier, not after it: no peer writes into this kernel's VMEM before the barrier, and these copies are local.
    ``one_hop_fc`` (without ``split_reductions``): the fc reduction is one hop, each lane's BF16 chunk partial sent
    to the 15 group peers (``gather_recv`` entry ``8 host + lane``), each chunk's two host partials added at every
    rank: the cross-host exchange's sum, without the host gather after it. ``two_hop_reductions`` (without
    ``split_reductions``): the o and down reductions send each chunk's BF16 partial to its owner lane on both hosts
    (``local_recv`` entry ``8 host + lane``), which sums each host's partials as the reduce-scatter does and adds
    the two BF16-rounded sums as the cross-host exchange does, then gathers over the host: no exchange hop.
    ``late_slot0_bias``: the Markov slot-0 bias is computed in the Markov sampling (as with ``commit_rows`` or
    ``lent_projections``), not after layer 0's o projection and held through the layers and the LM head.
    ``split_copies``: each MLP quarter, fc piece and LM head chunk copy is ``COPY_PARTS`` row-range DMAs on one
    semaphore, waited together. ``fc_first``: layer 0's first MLP quarters and the Markov ``w2t`` start once the fc
    stream is read, not beside it: the fc pieces, which the first reduction waits for, share HBM with fewer copies.
    ``mlp_slots`` (with whole projections): each MLP gate/up weight streams its quarters through that many slots,
    quarter ``n`` into slot ``n % mlp_slots`` once quarter ``n - mlp_slots``'s matmul is done; the slots past the first
    are views of a raw ``a_buf``, idle after the fc stream, so they start loading there and stream the next layer's
    first quarters under the reductions between two MLPs. ``lm_ring`` (with whole projections): the LM head streams
    its chunks through a slot in each buffer the last layer is done with, in the order it is done with them (``q_buf``
    and ``o_buf``'s first 256 columns, the MLP quarter slots, ``down_buf`` as ``LM_DOWN_SLOTS`` chunks), each slot's
    first chunk loading as the last layer frees it. ``early_weights``: layer 0's q, kv and o copies and the first fc
    piece's copy start once the verify logits have landed, under the acceptance's exchange, not with the fc stream.
    ``mlp_lead`` (with whole projections): each layer's first gate and up quarters load into ``q_buf`` and ``o_buf``'s
    first 256 columns once the layer's q and o matmuls have read them, under its attention and o reduction, and the
    next layer's q and o weights load after the MLP; the other quarters stream through the ``mlp_slots`` slots.
    ``paired_mlp_dots``: each quarter's gate and up copies are waited together before its two dots, which then
    share a scheduling region and run on both MXUs (a 256-column dot fills one), not each alone after its wait.
    ``grouped_lm_dots``: the LM head waits ``LM_DOT_GROUP`` chunks, then runs their dots, then starts their slots'
    next copies, so the chunks' 256-column dots share both MXUs. ``projection_dots_first`` (with whole or lent
    projections): a reduction stages all eight chunk partials of its projection, then starts their sends, not
    each chunk's sends right after its dot: a DMA start ends the dot's scheduling region, so each chunk dot drained
    alone. ``scores_first`` (with ``paired_visits``): a visit pair runs both visits' score products before either's
    softmax (:func:`visit_pair`). ``fc_partial_in_stage`` (with ``row_pair_wires``): the fc stream sums its partial
    in ``stage``'s first two chunk slots, idle until the first o projection, not in ``fc_part`` (then unused).
    ``pair_lm``: rank ``r`` and its twin ``r ^ 16`` hold the same vocabulary rows, so each streams only its group's
    half of them (TP32 shard ``i + 16 group``) through the LM head, for its own rows and the twin's (``h_ref`` holds
    ``2 T`` rows, the twin's normed rows sent into the second ``T``), and sends the twin its rows' logits of that
    half, a dot group at a time through ``PAIR_LM_SEND_SLOTS`` staging slots (the last scratch ref). Every logit is
    the same full-K dot of the same row and column.
    ``fp8`` (with ``ring_in_place``): the ring is FP8 (``dspark.ring_cache_shape``, uint8): a visit
    attends the slice's exact BF16 values with its K scales on the scores and its V scales on the probabilities,
    and writes its new rows quantized into ``dspark.RING_FP8_TILE_ROWS``-row tiles and their scales into the
    scale tiles of their slots (slab buffers 2 and 3).
    ``verify_row_runs`` (with ``lent_projections``): the logits operand is the verify's final rows ``[TT, hidden]``
    (BF16, in the verify stack's row order) and an operand after ``previous`` is this rank's TP32 shard of the
    target's LM head ``[hidden, 5120]``: the kernel projects the rows through it itself (:func:`_verify_lm_argmax`)
    instead of reading the verify's logits. A run ``(row, source, count)``: request rows ``row ..`` are stack rows
    ``source ..`` (whole 8-row tiles). ``lent_mlp_quarters`` (with ``lent_projections``, ``early_lm_chunks`` and
    ``lm_q_buffer``): each MLP weight streams its quarters through two slots, quarter h in slot h % 2, so a layer's
    first two quarters land before its MLP and each later quarter's copy starts two products ahead. The second slots
    are lent: the up weight's by ``q_buf`` (from the layer's q product, the next layer's q fetched after the MLP)
    and the gate weight's by the raw logits buffer (from the layer's last o product, the next layer's o fetched after
    the MLP)."""
    layers, window, hidden = c.layers, c.window, c.hidden
    if fp8 and not (ring_in_place and new_row_tiles):
        raise ValueError("the FP8 ring is written in place by new-row tiles")
    tile_rows = RING_FP8_TILE_ROWS if fp8 else SLAB_COMMIT_ROWS  # rows of a new-row tile
    if slab_height % 16 or window % slab_height or block > slab_height:
        raise ValueError("a new-row slab is whole BF16 tiles dividing the window, at least a block")
    RT = total
    R = total // 2  # requests per group
    rows = 4 if block <= 4 else ROWS
    T = R * rows  # the group's rows
    TT = RT * rows
    kv_width = 2 * c.head_dim
    q_width = HEADS * c.head_dim  # 384
    scale = c.head_dim ** -0.5

    # DMA semaphores: 0 logits, 1 fc, 2..7 layer weights, 8 w2t, 9 own RS chunk, 10 the second fc buffer (double_fc),
    # 11 + j embed, 11 + R + j / 11 + 2R + j RoPE (anchor / new), 11 + 4R/5R + j w1, 11 + 6R .. the ring slices, then their slabs.
    SEM_FC, SEM_W2T, SEM_OWN, SEM_FC2 = 1, 8, 9, 10
    SEM_EMBED = 11
    SEM_RING = 11 + 6 * R
    SEM_SLAB = SEM_RING + ring_buffers
    SEM_MLP = SEM_SLAB + ring_buffers  # the MLP quarter slots past the first: gate, up for each
    SEM_LM = SEM_MLP + 2 * (mlp_slots - 1)  # the LM head chunk slots (lm_ring)
    lm_slot_count = 2 + 2 * mlp_slots + LM_DOWN_SLOTS if lm_ring else 0
    SEM_LEAD = SEM_LM + lm_slot_count  # each layer's first gate and up quarters (mlp_lead)
    DMA_SEMS = SEM_LEAD + 2 * mlp_lead
    if ring_buffers > 2 and (ring_buffers % 2 or R % ring_buffers):
        raise ValueError("a deep draft ring takes an even buffer count dividing the group's requests")
    if split_reductions and (not row_pair_wires or T % 16 or T < 32):
        raise ValueError("the draft splits its reductions into two row parts of whole row-pair word tiles")
    if early_lm_chunks and not eager_mlp_refills:
        raise ValueError("the draft starts its LM head chunks in the last layer only with eager MLP refills")
    if lm_chunk_pieces and hidden % (16 * LM_CHUNK_PIECES):
        raise ValueError("the draft copies an LM head chunk in row pieces of whole BF16 tiles")
    if lm_down_buffer and not (lent_projections and lm_q_buffer and early_lm_chunks):
        raise ValueError("the draft streams LM head chunks through its down buffer only with lent projections and "
                         "the early q buffer chunk")
    if chip_gather and not split_reductions:
        raise ValueError("the draft gathers by chip only with split reductions")
    if {1, *CHIP_GATHER_PEERS, *(o ^ 1 for o in CHIP_GATHER_PEERS)} != set(range(1, 8)):
        raise ValueError("CHIP_GATHER_PEERS names one core of each other chip of the host")
    if split_attention and (not (split_reductions and batched_head_dots and (whole_projections or lent_projections))
                            or R % 4 or T % 32):
        raise ValueError("the draft splits its attention by request halves only with split reductions, batched head "
                         "dots, whole or lent projections and whole visit pairs a half")
    if (one_hop_fc or two_hop_reductions) and split_reductions:
        raise ValueError("the draft's one-hop fc and two-hop reductions do not split by row halves")
    if fc_partial_in_stage and (not row_pair_wires or T % 16):
        raise ValueError("the draft sums its fc partial in the stage buffer only in whole row-pair word tiles")
    if field_rows and T > 128:
        raise ValueError("the draft sends argmax field rows only for up to 128 group rows")
    if fc_anchor_sends and (double_embed_fetch or not late_anchor_sends):
        raise ValueError("the draft sends anchor rows from the fc stream with one embedding block buffer and the "
                         "sends waited at the end")
    if mlp_slots > 1 and (lent_projections or not whole_projections):
        raise ValueError("the draft lends the fc buffer to MLP quarter slots only with whole projections")
    if lm_ring and (lent_projections or not whole_projections or 2 * MLP_PADDED != LM_DOWN_SLOTS * LM_CHUNK):
        raise ValueError("the draft streams its LM head through the last layer's whole buffers only")
    if mlp_lead and (lent_projections or not whole_projections):
        raise ValueError("the draft lends its q and o buffers to MLP quarters only with whole projections")
    if early_weights and lent_projections:
        raise ValueError("the draft starts layer 0's weights early only into their own buffers")
    if split_copies and (FC_PIECE % (16 * COPY_PARTS) or hidden % (16 * COPY_PARTS)):
        raise ValueError("the draft splits its weight copies into whole BF16 row tiles")
    verify_lm_head = bool(verify_row_runs)
    if verify_lm_head and (not lent_projections or commit_rows):
        raise ValueError("the draft projects the verify rows itself only with lent projections, without the commit")
    if lent_mlp_quarters and (not (lent_projections and early_lm_chunks and lm_q_buffer) or fc_first or mlp_lead):
        raise ValueError("the draft lends its MLP quarters second slots only with lent projections and the early LM "
                         "head chunks in the q buffer")
    SEM_TWIN = SEMS_PER_SLOT + SEM_BCAST  # remote semaphores 160, 161 (slot 1's unused broadcast range)
    SEM_PAIR_H = SEM_TWIN + 2  # pair_lm: the twin's normed rows, then each staging slot's logits
    SEM_PAIR_LOGITS = SEM_PAIR_H + 1
    lm_dot_group = LM_DOT_GROUP if grouped_lm_dots else 1
    if pair_lm and (lent_projections or T % 8 or SHARD_VOCAB % (lm_dot_group * LM_CHUNK)):
        raise ValueError("the draft splits its LM head over the pair only with its logits buffer idle through the "
                         "layers, whole FP32 row tiles a group and whole dot groups a vocabulary half")

    def body(scalars, *refs):
        aux_hbm, positions_hbm, logits_hbm, previous_hbm = refs[:4]
        refs = refs[4:]
        if verify_lm_head:  # logits_hbm: the verify's final rows
            verify_lm_hbm, refs = refs[0], refs[1:]
        weights = dict(zip(WEIGHT_NAMES, refs[: len(WEIGHT_NAMES)], strict=True))
        cache_in = refs[len(WEIGHT_NAMES)]
        commit_inputs = 2 if commit_rows else 0
        state_bank, accepted_states = refs[len(WEIGHT_NAMES) + 1: len(WEIGHT_NAMES) + 1 + commit_inputs] or (None,) * 2
        refs = refs[commit_inputs:]
        outputs = 2 if ring_in_place else 3
        tokens_out, positions_out, *cache_out = refs[len(WEIGHT_NAMES) + 1: len(WEIGHT_NAMES) + 1 + outputs]
        cache_out = cache_out[0] if cache_out else None
        scratch = refs[len(WEIGHT_NAMES) + 1 + outputs:]
        small = dict(zip(SMALL_NAMES, scratch[: len(SMALL_NAMES)], strict=True))
        if pair_lm:
            *scratch, pair_send = scratch
        if batched_head_dots:
            *scratch, heads_ref, outs_ref = scratch
        if commit_rows:
            *scratch, commit_sems, commit_counters = scratch
        (
            aux_ref, a_buf, q_buf, kv_buf, o_buf, gate_buf, up_buf, down_buf, w2t_buf, w1_blk, embed_blk, bcast_buf,
            rope_blk, ring_vmem, logits_vmem, fc_part, tokens_v, stage, local_recv, host_packed, gather_recv,
            tiny_recv, argmax_send, argmax_recv, newkv_buf, x_ref, ctx_ref, h_ref, q_ref, blk_ref, att_ref, allowed_ref,
            slab_buf, dma_sems, small_sems, sends, recvs,
        ) = scratch[len(SMALL_NAMES):]
        if fc_partial_in_stage:  # [T, 896] FP32: two [T / 2, 896] wire slots
            fc_part = pool_alias.view(stage.at[0, pl.ds(0, 2)], (T, CHUNK), jnp.float32)
        if pair_lm:  # [2 T, 7168]: this rank's normed rows, then the twin's for the LM head
            pair_rows, h_ref = h_ref, h_ref.at[pl.ds(0, T)]
        mlp_refs = {"gate": [gate_buf], "up": [up_buf]}  # each MLP weight's quarter slots
        if mlp_slots > 1:  # a_buf is raw: the fc pieces, then the other quarter slots
            bf16 = jnp.dtype(jnp.bfloat16)
            a_raw, fc_shape, quarter_shape = a_buf, (2,) * double_fc + (FC_PIECE, CHUNK), (hidden, MLP_QUARTER)
            a_buf = pool_alias.view(a_raw.at[pl.ds(0, pool_alias.storage_size(fc_shape, bf16) // 128)], fc_shape,
                                    jnp.bfloat16)
            quarter_rows = pool_alias.storage_size(quarter_shape, bf16) // 128
            for index in range(2 * (mlp_slots - 1)):
                name = ("gate", "up")[index % 2]
                mlp_refs[name].append(pool_alias.view(a_raw.at[pl.ds(index * quarter_rows, quarter_rows)],
                                                      quarter_shape, jnp.bfloat16))
        if lm_ring or mlp_lead:  # o_buf's VMEM as [7168, 384]: its first 256 columns take a quarter or a chunk
            o_wide = pool_alias.view(o_buf, (hidden, q_width), jnp.bfloat16)
        lead_refs = {}  # with mlp_lead: the slots of each layer's first gate and up quarters
        if mlp_lead:
            lead_refs = {"gate": q_buf.at[:, pl.ds(0, MLP_QUARTER)], "up": o_wide.at[:, pl.ds(0, MLP_QUARTER)]}
        lm_slots = []  # with lm_ring: the LM head chunk slots, in the order the last layer frees them
        if lm_ring:
            down_chunks = pool_alias.view(down_buf, (LM_DOWN_SLOTS, hidden, LM_CHUNK), jnp.bfloat16)
            lm_slots = [q_buf.at[:, pl.ds(0, LM_CHUNK)], o_wide.at[:, pl.ds(0, LM_CHUNK)]]
            for quarter in range(4 * layers - mlp_slots, 4 * layers):  # each MLP slot once its last quarter is read
                lm_slots += [mlp_refs[name][quarter % mlp_slots] for name in ("gate", "up")]
            lm_slots += [down_chunks.at[i] for i in range(LM_DOWN_SLOTS)]
        commit = None
        if commit_rows:  # w2t_buf is the raw VMEM of the w2t weight, staging the states until the last layer
            commit = _StateCommit(scalars, 3 * RT, commit_rows, state_bank, accepted_states,
                                  _StateCommit.pool_views(w2t_buf, state_bank), commit_sems, commit_counters,
                                  null_period)
            w2t_buf = pool_alias.view(w2t_buf, (c.markov_rank, VOCAB), jnp.bfloat16)
        lent_chunks = {}  # with lent_projections: name -> each chunk's [rows, 896] slot, and whether it is in a_buf
        if lent_projections:
            w2t_raw, w2t_buf = w2t_buf, pool_alias.view(w2t_buf, (c.markov_rank, VOCAB), jnp.bfloat16)
            fc_rows = a_buf
            o_rows, down_rows = q_width, 2 * MLP_PADDED
            o_own, down_own = _lent_slot_counts()
            pool_shape = (LENT_W2T_DOWN * down_rows + o_rows, CHUNK)
            pool_bytes = pool_alias.storage_size(pool_shape, jnp.dtype(jnp.bfloat16))
            pool = pool_alias.view(w2t_raw.at[pl.ds(0, pool_bytes // 128)], pool_shape, jnp.bfloat16)
            logits_raw, logits_vmem = logits_vmem, pool_alias.view(logits_vmem, (TT, SHARD_VOCAB), jnp.float32)
            logits_pool_shape = (LENT_LOGITS_O * o_rows, CHUNK)
            logits_pool_bytes = pool_alias.storage_size(logits_pool_shape, jnp.dtype(jnp.bfloat16))
            logits_pool = pool_alias.view(logits_raw.at[pl.ds(0, logits_pool_bytes // 128)], logits_pool_shape,
                                          jnp.bfloat16)

            if double_fc:  # the second fc piece in the down slots (filled after the fc stream), its aux columns
                aux_shape = (T, FC_PIECE)  # in the logits buffer past its o slots
                aux_rows = pool_alias.storage_size(aux_shape, jnp.dtype(jnp.bfloat16)) // 128
                second_fc = (down_buf.at[pl.ds(0, FC_PIECE)],
                             pool_alias.view(logits_raw.at[pl.ds(logits_pool_bytes // 128, aux_rows)], aux_shape,
                                             jnp.bfloat16))

            def slots(ref, start, count, height):
                return [ref.at[pl.ds(start + i * height, height)] for i in range(count)]

            lent_chunks["o"] = ([(ref, False) for ref in slots(o_buf, 0, o_own, o_rows)]
                                + [(ref, False) for ref in slots(logits_pool, 0, LENT_LOGITS_O, o_rows)]
                                + [(pool.at[pl.ds(LENT_W2T_DOWN * down_rows, o_rows)], False)]
                                + [(ref, True) for ref in slots(fc_rows, down_rows, 2, o_rows)])
            lent_chunks["down"] = ([(ref, False) for ref in slots(pool, 0, LENT_W2T_DOWN, down_rows)]
                                   + [(fc_rows.at[pl.ds(0, down_rows)], True)]
                                   + [(ref, False) for ref in slots(down_buf, 0, down_own, down_rows)])

        if verify_lm_head:  # the rows, sums and running argmax in the raw logits buffer (idle before the fc)
            verify_views = []
            offset = 0
            for shape, dtype in (((TT, hidden), jnp.bfloat16), ((TT, VERIFY_LM_COLUMNS), jnp.float32),
                                 ((TT, 128), jnp.float32), ((TT, 128), jnp.int32), ((TT, 128), jnp.float32)):
                size = pool_alias.storage_size(shape, jnp.dtype(dtype)) // 128
                verify_views.append(pool_alias.view(logits_raw.at[pl.ds(offset, size)], shape, dtype))
                offset += size
            if offset > logits_raw.shape[0]:
                raise ValueError("the draft's logits buffer is too small for the verify rows and their sums")
            verify_rows = verify_views[0]
            slots_shape = (VERIFY_LM_SLOTS * VERIFY_LM_PART, VERIFY_LM_COLUMNS)
            slots_size = pool_alias.storage_size(slots_shape, jnp.dtype(jnp.bfloat16)) // 128
            if slots_size > w2t_raw.shape[0]:
                raise ValueError("the draft's w2t buffer is too small for the verify LM head's weight chunks")
            verify_slots = pool_alias.view(w2t_raw.at[pl.ds(0, slots_size)], slots_shape, jnp.bfloat16)

        def pump():
            if commit is not None:
                commit.pump()

        def pump_until_landed(sem_index, dst):
            """With the state commit, pump it until the incoming copy into ``dst`` on ``sem_index`` has landed."""
            if commit is not None:
                commit.pump_until(recvs.at[sem_index], math.prod(dst.shape) * dst.dtype.itemsize // 32)

        def wait_remote(item, sem_index, dst, send=True):
            """``item.wait()`` (only its receive without ``send``); with the state commit, pumping it until the
            incoming copy has landed."""
            pump_until_landed(sem_index, dst)
            if send:
                item.wait()
            else:
                item.wait_recv()

        rank = jax.lax.axis_index("tp")
        lane = rank % 8
        group = rank // GROUP
        grank = rank % GROUP
        local_host = (rank // 8) % 2
        first = group * R  # this group's first request
        new_position = jnp.stack([scalars[first + j] for j in range(R)])  # [R]
        forced_count = jnp.stack([scalars[RT + first + j] for j in range(R)])
        forced_anchor = jnp.stack([scalars[2 * RT + first + j] for j in range(R)])

        current_phase = [None]

        def phase(name):
            if current_phase[0] is not None:
                _phase_end(current_phase[0])
            current_phase[0] = _phase_start(name) if name else None

        def copy(src, dst, sem):
            return tpu.make_async_copy(src, dst, dma_sems.at[sem])

        def weight_copy(src, dst, semaphore):
            """``src`` into ``dst`` on DMA ``semaphore``; with ``split_copies`` as row ranges started and waited
            together (more DMAs in flight)."""
            if not split_copies:
                return tpu.make_async_copy(src, dst, semaphore)
            rows = src.shape[0] // COPY_PARTS
            return _CopyGroup([(tpu.make_async_copy(src.at[pl.ds(p * rows, rows)], dst.at[pl.ds(p * rows, rows)],
                                                    semaphore), None) for p in range(COPY_PARTS)])

        def remote(src, dst, sem_index, peer):
            return tpu.make_async_remote_copy(
                src, dst, sends.at[sem_index], recvs.at[sem_index],
                device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
            )

        def exchange(src_of, dst_of, offsets, base, slot):
            copies = [
                remote(src_of(offset), dst_of(offset), slot * SEMS_PER_SLOT + base + offset, rank ^ offset)
                for offset in offsets
            ]
            for item in copies:
                item.start()
            for offset, item in zip(offsets, copies, strict=True):
                wait_remote(item, slot * SEMS_PER_SLOT + base + offset, dst_of(offset))

        # ---------------- group collectives ----------------
        def wire_pack(value_bf16):
            return _pack_row_pairs(value_bf16) if row_pair_wires else pack(value_bf16)

        def wire_unpack(words):
            return _unpack_row_pairs(words) if row_pair_wires else unpack(words, T, CHUNK)

        def host_reduce_gather(chunk32, slot, dest, residual):
            """FP32 [T, 896] chunk partial of this host lane -> the group's [T, 7168] sum (BF16-rounded), into
            ``dest`` (added to it with ``residual``) one 896-column chunk at a time: no full-row FP32 value."""
            if split_reductions:
                return host_reduce_gather_halves(
                    slot, lambda h: chunk32[reduction_parts[h][0]:sum(reduction_parts[h])], dest, residual)
            with _phase("ar_host"):
                host_packed[slot, local_host] = wire_pack(_bf16(chunk32))
                pump()
                exchange(lambda o: host_packed.at[slot, local_host], lambda o: host_packed.at[slot, local_host], (8,),
                         SEM_HOST, slot)
                reduced = wire_unpack(host_packed[slot, 0]) + wire_unpack(host_packed[slot, 1])
            host_gather(reduced, slot, dest, residual)

        def host_gather(reduced, slot, dest, residual):
            """This lane's FP32 [T, 896] chunk sum -> every chunk's BF16-rounded sum, gathered over the host, into
            ``dest`` (added to it with ``residual``)."""
            with _phase("ar_gather"):
                gather_recv[slot, lane] = wire_pack(_bf16(reduced))
                pump()
                exchange(lambda o: gather_recv.at[slot, lane], lambda o: gather_recv.at[slot, lane], range(1, 8),
                         SEM_GATHER, slot)
                for j in range(8):
                    columns = pl.ds(j * CHUNK, CHUNK)
                    part = wire_unpack(gather_recv[slot, j])
                    dest[:, columns] = _bf16(_f32(dest[:, columns]) + part if residual else part)

        def fc_one_hop(chunk32, dest):
            """:func:`host_reduce_gather` of the fc partial (no residual) in one hop (``one_hop_fc``): this lane's
            BF16 partial to every group peer, then each chunk's host 0 plus host 1 partial, as the exchange adds
            them."""
            entry = 8 * local_host + lane
            with _phase("ar_gather"):
                gather_recv[0, entry] = wire_pack(_bf16(chunk32))
                pump()
                exchange(lambda o: gather_recv.at[0, entry], lambda o: gather_recv.at[0, entry], range(1, GROUP),
                         SEM_GATHER, 0)
                for j in range(8):
                    columns = pl.ds(j * CHUNK, CHUNK)
                    dest[:, columns] = _bf16(wire_unpack(gather_recv[0, j]) + wire_unpack(gather_recv[0, 8 + j]))

        # split_reductions: each row part's wire words (_reduction_parts).
        reduction_parts = _reduction_parts(T) if split_reductions else ()
        word_halves = [pl.ds(first // 2, count // 2) for first, count in reduction_parts]

        def host_reduce_gather_halves(slot, chunk_of, dest, residual):
            """:func:`host_reduce_gather` by row parts (:func:`_reduction_parts`), part ``h``'s FP32 chunk partial
            ``chunk_of(h)`` and its wires on semaphore slot ``h``: part 0's host gather starts while part 1's
            cross-host exchange flies. The same sums of the same values."""
            if slot:
                raise ValueError("the draft's split reductions take semaphore slot 1 for their second half")
            halves = [(words, pl.ds(*part)) for words, part in zip(word_halves, reduction_parts)]  # (words, rows)
            host_copies, gather_copies = [], []
            with _phase("ar_host"):
                for h, (words, _) in enumerate(halves):
                    host_packed[0, local_host, words] = wire_pack(_bf16(chunk_of(h)))
                    item = remote(host_packed.at[0, local_host, words], host_packed.at[0, local_host, words],
                                  h * SEMS_PER_SLOT + SEM_HOST + 8, rank ^ 8)
                    item.start()
                    host_copies.append(item)
                for h, (words, _) in enumerate(halves):
                    pump()
                    wait_remote(host_copies[h], h * SEMS_PER_SLOT + SEM_HOST + 8, host_packed.at[0, local_host, words])
                    reduced = wire_unpack(host_packed[0, 0, words]) + wire_unpack(host_packed[0, 1, words])
                    gather_recv[0, lane, words] = wire_pack(_bf16(reduced))
                    if chip_gather:
                        items = _ChipGather(lambda src, dst, index, offset: remote(src, dst, index, rank ^ offset),
                                            lambda j, words=words: gather_recv.at[0, j, words], lane,
                                            h * SEMS_PER_SLOT + SEM_GATHER, pump_until_landed)
                        items.start()
                    else:
                        items = [remote(gather_recv.at[0, lane, words], gather_recv.at[0, lane, words],
                                        h * SEMS_PER_SLOT + SEM_GATHER + offset, rank ^ offset)
                                 for offset in range(1, 8)]
                        for item in items:
                            item.start()
                    gather_copies.append(items)
            with _phase("ar_gather"):
                if chip_gather:  # both halves' relays before either half's adds
                    for items in gather_copies:
                        items.relay()
                for h, (words, rows_h) in enumerate(halves):
                    pump()
                    if chip_gather:
                        gather_copies[h].wait()
                    else:
                        for offset, item in enumerate(gather_copies[h], start=1):
                            wait_remote(item, h * SEMS_PER_SLOT + SEM_GATHER + offset, gather_recv.at[0, lane, words])
                    for j in range(8):
                        columns = pl.ds(j * CHUNK, CHUNK)
                        part = wire_unpack(gather_recv[0, j, words])
                        dest[rows_h, columns] = _bf16(_f32(dest[rows_h, columns]) + part if residual else part)

        def norm_rows(src, weight, dst):
            """``_rms_norm`` of ``src``'s rows into ``dst`` in 32-row blocks."""
            step = math.gcd(T, 32)
            for start in range(0, T, step):
                dst[pl.ds(start, step)] = _rms_norm(src[pl.ds(start, step)], weight, eps)

        def all_reduce_start(lhs_bf16, weight_ref, slot, refill, refill_sem, name):
            """Project through a chunk-permuted ``[K, 7168]`` weight streamed one 896-column chunk at a time
            (double-buffered with a view of ``a_buf``; whole, or in ``lent_chunks[name]``'s slots, without
            refills); chunk k goes to peer ``rank ^ k`` after its matmul (with ``two_hop_reductions`` also to ``rank ^
            k ^ 8``; with ``split_reductions`` its first row part (:func:`_reduction_parts`) on semaphore slot 0 right
            after the matmul, the second parts on slot 1 after the last matmul)."""
            copies, own, second_halves, far_copies = [], None, [], []
            # two_hop_reductions: o and down alternate local_recv slots and far semaphore slots, so a far peer's next
            # partials wait for this rank's far partials of the reduction in between, sent after its reads.
            parity = int(name == "down")
            recv_slot = parity if two_hop_reductions else slot
            entry = 8 * local_host + lane if two_hop_reductions else lane  # this rank's partials at their owners
            if not (lent_projections or whole_projections):
                spare = a_buf.at[(0,) * double_fc + (pl.ds(0, weight_ref.shape[0]), pl.ds(0, CHUNK))]
            pending_refill = None
            dots_first = projection_dots_first and (lent_projections or whole_projections)
            if dots_first:  # every chunk's partial staged before any send: the dots share a scheduling region
                for k in range(8):
                    current = lent_chunks[name][k][0] if lent_projections else weight_ref.at[:, pl.ds(k * CHUNK, CHUNK)]
                    stage[slot, k] = wire_pack(_bf16(_dot(lhs_bf16, current[...])))
            for k in range(8):
                if not dots_first:
                    if lent_projections:  # every chunk is in its slot: no refills
                        current = lent_chunks[name][k][0]
                    elif whole_projections:  # the whole weight is in ``weight_ref``: no refills
                        current = weight_ref.at[:, pl.ds(k * CHUNK, CHUNK)]
                    else:
                        current = weight_ref if k % 2 == 0 else spare
                        if pending_refill is not None:
                            pending_refill.wait()
                        if k < 7:
                            destination = spare if k % 2 == 0 else weight_ref
                            pending_refill = copy(refill.at[:, pl.ds((k + 1) * CHUNK, CHUNK)], destination,
                                                  refill_sem)
                            pending_refill.start()
                    partial = _dot(lhs_bf16, current[...])  # [T, 896] FP32
                    stage[slot, k] = wire_pack(_bf16(partial))
                if two_hop_reductions:  # the chunk's owner on the other host
                    far = remote(stage.at[slot, k], local_recv.at[recv_slot, entry],
                                 parity * SEMS_PER_SLOT + SEM_HOST + k, rank ^ k ^ 8)
                    far.start()
                    far_copies.append(far)
                if k == 0:
                    own = copy(stage.at[slot, 0], local_recv.at[recv_slot, entry], SEM_OWN)
                    own.start()
                elif split_reductions:
                    halves = [remote(stage.at[slot, k, words], local_recv.at[slot, lane, words],
                                     h * SEMS_PER_SLOT + SEM_RS + k, rank ^ k) for h, words in enumerate(word_halves)]
                    halves[0].start()
                    second_halves.append(halves[1])
                    copies.append(halves)
                else:
                    item = remote(stage.at[slot, k], local_recv.at[recv_slot, entry], slot * SEMS_PER_SLOT + SEM_RS + k,
                                  rank ^ k)
                    item.start()
                    copies.append(item)
            for item in second_halves:
                item.start()
            return own, copies, far_copies, parity

        def all_reduce_start_half(lhs_bf16, weight_ref, name, h, copies, own):
            """Row half ``h`` of :func:`all_reduce_start` with ``split_reductions`` (whole or lent weights): each
            chunk's half partial goes to its peer on semaphore slot ``h`` right after its matmul. ``copies`` collects
            each peer's [half 0, half 1] copies; ``own`` is half 0's own-chunk copy, waited before half 1's
            reuses its semaphore. Returns this half's own-chunk copy."""
            words = word_halves[h]

            def stage_half(k):
                current = lent_chunks[name][k][0] if lent_projections else weight_ref.at[:, pl.ds(k * CHUNK, CHUNK)]
                partial = _dot(lhs_bf16, current[...])  # [T / 2, 896] FP32
                stage[0, k, words] = wire_pack(_bf16(partial))

            if projection_dots_first:  # every chunk's half partial staged before any send
                for k in range(8):
                    stage_half(k)
            for k in range(8):
                if not projection_dots_first:
                    stage_half(k)
                if k == 0:
                    if own is not None:
                        own.wait()
                    own = copy(stage.at[0, 0, words], local_recv.at[0, lane, words], SEM_OWN)
                    own.start()
                    continue
                item = remote(stage.at[0, k, words], local_recv.at[0, lane, words], h * SEMS_PER_SLOT + SEM_RS + k,
                              rank ^ k)
                item.start()
                if h == 0:
                    copies.append([item])
                else:
                    copies[k - 1].append(item)
            return own

        def all_reduce_finish(handles, slot, dest):
            own, copies, far_copies, parity = handles
            pump()
            if split_reductions:
                def chunk_of(h):  # half h's chunk once its partials have landed
                    words = word_halves[h]
                    with _phase("ar_rs"):
                        for k, halves in enumerate(copies, start=1):
                            wait_remote(halves[h], h * SEMS_PER_SLOT + SEM_RS + k, local_recv.at[slot, lane, words])
                        if h == 0:
                            own.wait()
                        return sum(wire_unpack(local_recv[slot, k, words]) for k in range(8))

                host_reduce_gather_halves(slot, chunk_of, dest, True)
                return
            recv_slot = parity if two_hop_reductions else slot
            with _phase("ar_rs"):
                for k, item in enumerate(copies, start=1):
                    wait_remote(item, slot * SEMS_PER_SLOT + SEM_RS + k, local_recv.at[recv_slot, lane])
                own.wait()
                if two_hop_reductions:  # host h's partials in lane order, each sum BF16-rounded as the exchange's wire
                    for k, item in enumerate(far_copies):
                        wait_remote(item, parity * SEMS_PER_SLOT + SEM_HOST + k, local_recv.at[recv_slot, lane])
                    host_sums = [_f32(_bf16(sum(wire_unpack(local_recv[recv_slot, 8 * h + k]) for k in range(8))))
                                 for h in range(2)]
                    reduced = host_sums[0] + host_sums[1]
                else:
                    chunk = sum(wire_unpack(local_recv[recv_slot, k]) for k in range(8))
            if two_hop_reductions:
                host_gather(reduced, slot, dest, True)
            else:
                host_reduce_gather(chunk, slot, dest, True)

        def group_exchange(row_i32, slot):
            """One [R, 128] int32 row set from each group rank -> [16, R, 128] (axis 0 = group rank)."""
            tiny_recv[slot, grank] = row_i32
            exchange(lambda o: tiny_recv.at[slot, grank], lambda o: tiny_recv.at[slot, grank], range(1, GROUP),
                     SEM_TINY, slot)
            return tiny_recv[slot]

        # ---------------- the ring slice stream (this group's requests) ----------------
        # Visit v = layer * R + j streams request j's [window, 128] slice of ``layer`` into buffer v % 2 = j % 2 (R
        # is even); its two new-row slabs go back from ``slab_buf`` (waited at the buffer's next visit), so the
        # buffer takes the slice two visits on at once. With ``ring_buffers`` n > 2: buffer j % n, n visits on.
        def ring_in(request, layer, b):
            return copy(cache_in.at[first + request, layer], ring_vmem.at[b], SEM_RING + b)

        def slab_out(b, i, request=0, layer=0, start=0):
            if ring_in_place:  # ``start``: the tile's first ring row
                return copy(slab_buf.at[b, i], cache_in.at[first + request, layer, pl.ds(start, tile_rows)],
                            SEM_SLAB + b)
            if new_row_tiles:  # ``start``: the tile's first row in the slab
                tile = pl.ds(start, SLAB_COMMIT_ROWS)
                return copy(slab_buf.at[b, i], cache_out.at[request, layer, i, tile], SEM_SLAB + b)
            target = (cache_out.at[request, layer, i] if slab_outputs
                      else cache_out.at[first + request, layer, pl.ds(start, slab_height)])
            return copy(slab_buf.at[b, i], target, SEM_SLAB + b)

        # ---------------- prologue ----------------
        phase("g_prologue")
        if not copies_before_barrier:
            collectives32.barrier()
        small_sources = {
            "positions": positions_hbm.at[group], "previous": previous_hbm.at[group],
            **{name: weights[name] for name in VMEM_NAMES},
        }
        small_copies = [
            tpu.make_async_copy(small_sources[name], small[name], small_sems.at[index])
            for index, name in enumerate(SMALL_NAMES)
        ]
        for item in small_copies:
            item.start()
        if verify_lm_head:  # every verify row, in the stack's row order
            rows_copy = copy(logits_hbm, verify_rows, 0)
            rows_copy.start()
        else:
            logits_copy = copy(logits_hbm, logits_vmem, 0)  # every request's verify logits (this rank's TP32 shard)
            logits_copy.start()
        for j in range(min(R, ring_buffers)):
            ring_in(j, 0, j).start()
        if commit is not None:
            commit.start()
            commit.pump()
        if copies_before_barrier:  # the local copies above land while the barrier waits for the last rank
            collectives32.barrier()

        def quarter_slot(n):
            """MLP quarter ``n`` (``4 layer + half``)'s slot in ``mlp_refs``, or None for a ``lead_refs`` quarter."""
            if not mlp_lead:
                return n % mlp_slots
            return None if n % 4 == 0 else (3 * (n // 4) + n % 4 - 1) % mlp_slots

        def next_in_slot(n):
            """The quarter that takes quarter ``n``'s slot once its matmul is done, or None."""
            if mlp_lead:
                if n % 4 == 0:
                    return None
                k = 3 * (n // 4) + n % 4 - 1 + mlp_slots
                n_next = 4 * (k // 3) + k % 3 + 1
            else:
                n_next = n + mlp_slots
            return n_next if n_next < 4 * layers else None

        def quarter_ref(name, n):
            slot = quarter_slot(n)
            return lead_refs[name] if slot is None else mlp_refs[name][slot]

        first_quarters = [n for n in range(4 * layers) if quarter_slot(n) is not None][:mlp_slots]
        layer_buffers = {"q": q_buf, "kv": kv_buf, "o": o_buf, "down": down_buf}
        layer_sems = {"q": 2, "kv": 3, "o": 4, "gate": 5, "up": 6, "down": 7}

        def layer_copy(name, layer, half=0):
            if name in lent_chunks:  # every chunk into its slot, one semaphore: waited all before the first matmul
                return _CopyGroup([(copy(weights[name].at[layer, :, pl.ds(k * CHUNK, CHUNK)], ref, layer_sems[name]),
                                    in_fc) for k, (ref, in_fc) in enumerate(lent_chunks[name])])
            # Unless whole: the first 896-column chunk; the rest streams in all_reduce_start.
            if name in ("down", "o") and not whole_projections:
                return copy(weights[name].at[layer, :, pl.ds(0, CHUNK)], layer_buffers[name], layer_sems[name])
            if name in ("gate", "up"):  # one 256-channel quarter, into its slot
                slot = quarter_slot(4 * layer + half)
                if slot is None:
                    sem = SEM_LEAD + (name == "up")
                else:
                    sem = SEM_MLP + 2 * (slot - 1) + (name == "up") if slot else layer_sems[name]
                return weight_copy(weights[name].at[layer, :, pl.ds(half * MLP_QUARTER, MLP_QUARTER)],
                                   quarter_ref(name, 4 * layer + half), dma_sems.at[sem])
            return copy(weights[name].at[layer], layer_buffers[name], layer_sems[name])

        pieces = FC_IN // FC_PIECE
        fc_order = [(k, piece) for k in range(2) for piece in range(pieces)]  # k: TP32 quarter 2 lh + k

        def fc_buffers(i):  # piece i's (fc rows, aux columns) buffers and DMA semaphores
            if not double_fc:
                return a_buf, aux_ref, dma_sems.at[SEM_FC], small_sems.at[0]
            if lent_projections:
                fc_buf, aux_buf = (a_buf, aux_ref) if i % 2 == 0 else second_fc
            else:
                fc_buf, aux_buf = a_buf.at[i % 2], aux_ref.at[i % 2]
            return fc_buf, aux_buf, dma_sems.at[(SEM_FC, SEM_FC2)[i % 2]], small_sems.at[i % 2]

        def fc_copy(i):
            k, piece = fc_order[i]
            fc_buf, _, fc_sem, _ = fc_buffers(i)
            return weight_copy(weights["fc"].at[k, pl.ds(piece * FC_PIECE, FC_PIECE)], fc_buf, fc_sem)

        # ---------------- verify argmax (all 32 ranks), acceptance, anchor ----------------
        phase("g_accept")
        for item in small_copies:
            item.wait()
        if verify_lm_head:
            rows_copy.wait()
            _verify_lm_argmax(verify_rows, verify_lm_hbm, verify_slots, *verify_views[1:],
                              lambda index: dma_sems.at[index])
        else:
            logits_copy.wait()
        pump()
        early = {}  # early_weights: layer 0's q, kv and o copies, under the acceptance's exchange
        if early_weights:
            for name in ("kv", "q", "o"):
                early[name] = layer_copy(name, 0)
                early[name].start()
            fc_copy(0).start()
        # Every request's local argmax / runner-up over this rank's shard, 32 rows at a time.
        step = math.gcd(T, 32)  # blocks within one group's rows
        vocab_iota = jax.lax.broadcasted_iota(jnp.int32, (step, SHARD_VOCAB), 1)
        out_lane = jax.lax.broadcasted_iota(jnp.int32, (step, 128), 1)
        group_packets = [[] for _ in range(2)]
        for start in range(0, TT, step):
            if verify_lm_head:  # request rows start .. start + step from their stack rows
                pieces = [(source + max(start - row, 0), min(row + count, start + step) - max(row, start))
                          for row, source, count in verify_row_runs if row < start + step and start < row + count]
                local_best, local_id, local_second = (
                    jnp.concatenate([view[pl.ds(source, count), 0:1] for source, count in pieces], axis=0)
                    for view in verify_views[2:])
            else:
                verify_logits = logits_vmem[pl.ds(start, step)]  # [step, 5120] FP32
                local_best = jnp.max(verify_logits, axis=1, keepdims=True)
                local_id = jnp.min(jnp.where(verify_logits == local_best, vocab_iota, SHARD_VOCAB), axis=1,
                                   keepdims=True)
                local_second = jnp.max(jnp.where(vocab_iota == local_id, NEG, verify_logits), axis=1, keepdims=True)
            packet = jnp.where(
                out_lane == 0, jax.lax.bitcast_convert_type(local_best, jnp.int32),
                jnp.where(out_lane == 1, local_id + rank * SHARD_VOCAB,
                          jnp.where(out_lane == 2, jax.lax.bitcast_convert_type(local_second, jnp.int32), 0)),
            )
            if field_rows:
                group_packets[start // T].append(packet)
            else:
                argmax_send[start // T, pl.ds(start % T, step)] = packet
        if field_rows:  # each group's packets as field rows [ARGMAX_FIELDS, 128] (lane r: row r)
            for g in range(2):
                argmax_send[g] = _lanes_to_rows(jnp.concatenate(group_packets[g], axis=0), ARGMAX_FIELDS)
        # Each rank sends every peer the rows of the peer's group: offsets < 16 stay in the group.
        argmax_recv[rank] = argmax_send[group]
        accept_copies = [
            remote(argmax_send.at[group if offset < GROUP else 1 - group], argmax_recv.at[rank],
                   SEMS_PER_SLOT + SEM_TINY + offset, rank ^ offset)
            for offset in range(1, RANKS)
        ]
        for item in accept_copies:
            item.start()
        for offset, item in enumerate(accept_copies, start=1):
            wait_remote(item, SEMS_PER_SLOT + SEM_TINY + offset, argmax_recv.at[rank])

        def packet_field(source, index):  # source's field ``index`` of every row: [T, 1], or [1, 128] as a row
            if field_rows:
                return argmax_recv[source, index:index + 1]
            return argmax_recv[source][:, index:index + 1]

        # Running reduction over the 32 source ranks in rank order ([T, 1] state; a [32, R, rows, 1] value pads
        # every row group to a whole tile): the lowest rank wins ties, the runner-up is the larger of every rank's
        # second and the best of the ranks that did not win.
        best = second_best = seconds_max = None
        target_ids = None
        for source in range(RANKS):
            value = jax.lax.bitcast_convert_type(packet_field(source, 0), jnp.float32)
            second = jax.lax.bitcast_convert_type(packet_field(source, 2), jnp.float32)
            ident = packet_field(source, 1)
            if source == 0:
                best, target_ids, second_best, seconds_max = value, ident, jnp.full_like(value, NEG), second
                continue
            better = value > best
            second_best = jnp.where(better, best, jnp.maximum(second_best, value))
            target_ids = jnp.where(better, ident, target_ids)
            best = jnp.maximum(best, value)
            seconds_max = jnp.maximum(seconds_max, second)
        runner_up = jnp.maximum(seconds_max, second_best)
        if field_rows:  # back to [T, 1] columns
            row_index = jax.lax.broadcasted_iota(jnp.int32, (ARGMAX_FIELDS, 128), 0)
            fields = jnp.where(row_index == 0, jax.lax.bitcast_convert_type(best, jnp.int32),
                               jnp.where(row_index == 1, target_ids,
                                         jnp.where(row_index == 2, jax.lax.bitcast_convert_type(runner_up, jnp.int32),
                                                   0)))
            columns = _rows_to_lanes(fields, T)
            best = jax.lax.bitcast_convert_type(columns[:, 0:1], jnp.float32)
            target_ids = columns[:, 1:2]
            runner_up = jax.lax.bitcast_convert_type(columns[:, 2:3], jnp.float32)
        runner_up = runner_up.reshape(R, rows, 1)
        best = best.reshape(R, rows, 1)
        targets = target_ids.reshape(R, rows, 1)
        margins = best - runner_up
        previous_vector = small["previous"][...]  # [R, 128]
        row_iota_col = jax.lax.broadcasted_iota(jnp.int32, (R, rows, 1), 1)
        proposals = jnp.sum(
            jnp.where(jax.lax.broadcasted_iota(jnp.int32, (R, rows, 128), 2) == row_iota_col + OUT_DRAFTS,
                      jnp.broadcast_to(previous_vector[:, None, :], (R, rows, 128)), 0),
            axis=2, keepdims=True,
        )
        drafts_count = block - 1
        match_rows = (row_iota_col < drafts_count) & (proposals == targets)
        first_miss = jnp.min(jnp.where(match_rows | (row_iota_col >= drafts_count), block, row_iota_col), axis=1)
        first_miss = first_miss[:, 0]
        count = jnp.where(forced_count >= 0, forced_count, jnp.minimum(first_miss, drafts_count))
        anchor_token = jnp.sum(jnp.where(row_iota_col[:, :, 0] == count[:, None], targets[:, :, 0], 0), axis=1)
        anchor_token = jnp.where(forced_anchor >= 0, forced_anchor, anchor_token)
        anchor_position = new_position + count + 1
        result_vector = jnp.zeros((R, 128), jnp.int32) - 1
        result_lane = jax.lax.broadcasted_iota(jnp.int32, (R, 128), 1)
        field_row = jax.lax.broadcasted_iota(jnp.int32, (R, rows, 128), 1)
        field_lane = jax.lax.broadcasted_iota(jnp.int32, (R, rows, 128), 2)
        targets_row = jnp.sum(jnp.where(field_lane == field_row + OUT_TARGETS, targets, 0), axis=1)
        margins_row = jnp.sum(
            jnp.where(field_lane == field_row + OUT_MARGINS, jax.lax.bitcast_convert_type(margins, jnp.int32), 0),
            axis=1,
        )
        result_vector = jnp.where((result_lane >= OUT_TARGETS) & (result_lane < OUT_TARGETS + rows), targets_row,
                                  result_vector)
        result_vector = jnp.where((result_lane >= OUT_MARGINS) & (result_lane < OUT_MARGINS + rows), margins_row,
                                  result_vector)
        result_vector = jnp.where(result_lane == OUT_COUNT, count[:, None], result_vector)
        result_vector = jnp.where(result_lane == OUT_BONUS, anchor_token[:, None], result_vector)
        if rows < ROWS:
            padding = ((result_lane >= OUT_TARGETS + rows) & (result_lane < OUT_TARGETS + ROWS)) | (
                (result_lane >= OUT_MARGINS + rows) & (result_lane < OUT_MARGINS + ROWS)
            )
            result_vector = jnp.where(padding, 0, result_vector)
        tokens_v[...] = result_vector
        w1_copies = [[None] * R, [None] * R]

        def start_w1(tokens, slot):
            for j in range(R):
                start = pl.multiple_of((tokens[j] // 16) * 16, 16)
                item = copy(weights["w1"].at[pl.ds(start, 16)], w1_blk.at[slot, j], SEM_EMBED + (4 + slot) * R + j)
                item.start()
                w1_copies[slot][j] = item

        start_w1(anchor_token, 0)
        rope_copies = []
        for j in range(R):
            anchor_start = pl.multiple_of((anchor_position[j] // 8) * 8, 8)
            new_start = pl.multiple_of((new_position[j] // 8) * 8, 8)
            rope_copies += (
                copy(weights["rope"].at[pl.ds(anchor_start, 16)], rope_blk.at[0, j], SEM_EMBED + R + j),
                copy(weights["rope"].at[pl.ds(new_start, 16)], rope_blk.at[1, j], SEM_EMBED + 2 * R + j),
            )
        for item in rope_copies:
            item.start()
        if lent_mlp_quarters:  # each second slot's copies take its lender's semaphore: their copies never overlap
            quarter_shape = (hidden, MLP_QUARTER)
            quarter_rows = pool_alias.storage_size(quarter_shape, jnp.dtype(jnp.bfloat16)) // 128
            if quarter_rows > logits_raw.shape[0]:
                raise ValueError("the draft's logits buffer is too small for an MLP quarter")
            lent_slots = {"gate": (gate_buf, pool_alias.view(logits_raw.at[pl.ds(0, quarter_rows)], quarter_shape,
                                                             jnp.bfloat16)),
                          "up": (up_buf, q_buf.at[:, pl.ds(0, MLP_QUARTER)])}
            lent_slot_sems = {"gate": (layer_sems["gate"], layer_sems["o"]), "up": (layer_sems["up"], layer_sems["q"])}

            def lent_quarter_copy(name, layer, half):
                slot = half % 2
                return copy(weights[name].at[layer, :, pl.ds(half * MLP_QUARTER, MLP_QUARTER)], lent_slots[name][slot],
                            lent_slot_sems[name][slot])

            def refill_lent_quarter(name, layer, half):
                """With ``lent_mlp_quarters``, once quarter ``half``'s product of ``name`` is done: its slot takes
                quarter ``half + 2``, then the next layer's quarter 0 (or an LM head chunk); the last product returns
                the second slot to its lender (the next layer's o or q, or the LM head chunk in the q buffer)."""
                last = layer + 1 == layers
                if half < 2:
                    lent_quarters[name][half] = lent_quarter_copy(name, layer, half + 2)
                    lent_quarters[name][half].start()
                elif half == 2 and not last:
                    lent_quarters[name][0] = lent_quarter_copy(name, layer + 1, 0)
                    lent_quarters[name][0].start()
                elif half == 2:
                    chunk_copies[0 if name == "gate" else 1].start()
                elif not last:
                    lender = "o" if name == "gate" else "q"
                    pending[lender] = layer_copy(lender, layer + 1)
                    pending[lender].start()
                elif name == "up":
                    chunk_copies[2].start()

        # Anchor embeddings, from inside the group: token t's TP32 shard s = t // 5120 is held by group rank s % 16
        # (local rows (s // 16) * 5120 + t % 5120), which sends the row to the 15 group peers.
        shard = anchor_token // SHARD_VOCAB
        owner = shard % GROUP  # group rank
        owner_row = (shard // GROUP) * SHARD_VOCAB + anchor_token % SHARD_VOCAB

        def anchor_sends(j):
            return [remote(bcast_buf.at[j], bcast_buf.at[j], SEM_BCAST + j, rank ^ offset) for offset in range(1, GROUP)]

        def embed_block(j):
            return embed_blk.at[j % 2] if double_embed_fetch else embed_blk

        def embed_fetch(j):
            embed_start = pl.multiple_of((owner_row[j] // 16) * 16, 16)
            return copy(weights["embed"].at[pl.ds(embed_start, 16)], embed_block(j), SEM_EMBED + j)

        def send_anchor_row(j):  # on row j's owner
            item = embed_fetch(j)
            if not (double_embed_fetch or fc_anchor_sends):
                item.start()
            item.wait()
            row = _select_rows(_f32(embed_block(j)[...]), owner_row[j] % 16, 1)
            bcast_buf[j] = pack(_bf16(row))
            for item in anchor_sends(j):
                item.start()
            if not late_anchor_sends:
                for item in anchor_sends(j):
                    item.wait_send()

        if double_embed_fetch or fc_anchor_sends:
            pl.when(grank == owner[0])(lambda: embed_fetch(0).start())
        for j in range(0 if fc_anchor_sends else R):  # fc_anchor_sends: from the fc stream (fc_anchors)
            if double_embed_fetch and j + 1 < R:
                pl.when(grank == owner[j + 1])(lambda j=j: embed_fetch(j + 1).start())
            pl.when(grank == owner[j])(lambda j=j: send_anchor_row(j))

        def receive_anchor_rows():
            for j in range(R):
                @pl.when(grank != owner[j])
                def receive_anchor_row(j=j):
                    if commit is not None:
                        commit.pump_until(recvs.at[SEM_BCAST + j],
                                          math.prod(bcast_buf.shape[1:]) * bcast_buf.dtype.itemsize // 32)
                    remote(bcast_buf.at[j], bcast_buf.at[j], SEM_BCAST + j, rank).wait_recv()

        def w1_drain(slot):
            return [item for item in w1_copies[slot] if item is not None]

        # ---------------- fc ----------------
        phase("g_fc")
        pending = {name: early[name] if name in early else layer_copy(name, 0) for name in ("q", "kv", "o", "down")}
        # Each MLP weight's quarter copies in flight by quarter: first the first quarter of each slot.
        quarters = {name: {n: layer_copy(name, *divmod(n, 4)) for n in first_quarters} for name in ("gate", "up")}
        # A whole down weight waits for the fc stream to finish: layer 0 needs it last.
        whole = whole_projections or lent_projections
        after_fc = ("gate", "up") if fc_first else ()
        for name in ("kv", "q", "o", "gate", "up") + (() if whole else ("down",)):
            if name in after_fc or name in early:
                continue
            if name in lent_chunks:  # the a_buf slots after the fc stream
                pending[name].start(in_fc=False)
            else:
                (quarters[name][first_quarters[0]] if name in quarters else pending[name]).start()
        w2t_copy = copy(weights["w2t"], w2t_buf, SEM_W2T)
        early_w2t = commit is None and not lent_projections
        if early_w2t and not fc_first:
            w2t_copy.start()
        if lent_mlp_quarters:  # quarter 0 of each MLP weight is in flight; its second slot fills in layer 0
            assert first_quarters == [0]
            lent_quarters = {name: [quarters[name].pop(0), None] for name in ("gate", "up")}

        def aux_copy(i, lh):
            layer_index, lo = fc_aux_pieces(lh, hidden)[i]
            _, aux_buf, _, aux_sem = fc_buffers(i)
            return tpu.make_async_copy(aux_hbm.at[layer_index, group, :, pl.ds(lo, FC_PIECE)], aux_buf, aux_sem)

        # fc_anchor_sends: the anchor rows sent while piece i's copy flies, spread over the pieces.
        fc_anchors = [[j for j in range(R) if j * len(fc_order) // R == i] for i in range(len(fc_order))]
        if double_fc:  # piece i starts piece i + 1's copies before its own matmul
            if not early_weights:
                fc_copy(0).start()
            for lh in range(2):
                pl.when(local_host == lh)(lambda lh=lh: aux_copy(0, lh).start())
        for i in range(len(fc_order)):
            item = fc_copy(i)
            if not double_fc:
                if not (early_weights and i == 0):  # else started in the acceptance
                    item.start()
            elif i + 1 < len(fc_order):
                fc_copy(i + 1).start()
            for j in fc_anchors[i] if fc_anchor_sends else ():
                pl.when(grank == owner[j])(lambda j=j: send_anchor_row(j))
                if j + 1 < R:  # into the block row j was read from
                    pl.when(grank == owner[j + 1])(lambda j=j: embed_fetch(j + 1).start())
            for lh in range(2):
                @pl.when(local_host == lh)
                def fc_branch(lh=lh, i=i, item=item):
                    aux_item = aux_copy(i, lh)
                    if not double_fc:
                        aux_item.start()
                    elif i + 1 < len(fc_order):
                        aux_copy(i + 1, lh).start()
                    aux_item.wait()
                    item.wait()
                    fc_buf, aux_buf, _, _ = fc_buffers(i)
                    total = _dot(aux_buf[...], fc_buf[...])  # [T, 896]
                    if i == 0:
                        fc_part[...] = total
                    else:
                        fc_part[...] = fc_part[...] + total
            pump()
        if lent_projections:
            pending["o"].start(in_fc=True)
        if early_w2t and fc_first:
            w2t_copy.start()
        for name in after_fc:
            quarters[name][first_quarters[0]].start()
        for n in first_quarters[1:]:  # into a_buf, read by now
            for name in quarters:
                quarters[name][n].start()

        def refill_quarter(name, quarter):  # into a slot whose quarter was just read
            quarters[name][quarter] = layer_copy(name, *divmod(quarter, 4))
            quarters[name][quarter].start()
        if whole:
            pending["down"].start()
        if one_hop_fc:
            fc_one_hop(fc_part[...], ctx_ref)
        else:
            host_reduce_gather(fc_part[...], 0, ctx_ref, False)
        norm_rows(ctx_ref, small["hidden_norm"][...], ctx_ref)  # [T, 7168] context features

        # ---------------- positions, masks, RoPE ----------------
        phase("g_input")
        positions = small["positions"][...]  # [R, window]
        slot_lane = jax.lax.broadcasted_iota(jnp.int32, (R, window), 1)
        for k in range(block):
            positions_k = new_position + k
            positions = jnp.where(slot_lane == (positions_k % window)[:, None], positions_k[:, None], positions)
        small["positions"][...] = positions
        # This group's rows of the outputs, here and at the twin (rank ^ 16): every rank returns all requests.
        positions_copy = tpu.make_async_copy(small["positions"], positions_out.at[group], small_sems.at[1])
        positions_copy.start()
        positions_twin = remote(small["positions"], positions_out.at[group], SEM_TWIN + 1, rank ^ GROUP)
        positions_twin.start()
        context_allowed = (
            (positions >= 0) & (positions < anchor_position[:, None]) & (positions >= anchor_position[:, None] - window)
        )
        allowed_ref[pl.ds(0, R)] = jnp.where(context_allowed, 1, 0)
        row_iota6 = jax.lax.broadcasted_iota(jnp.int32, (HEADS * rows, 16), 0) % rows
        col_iota6 = jax.lax.broadcasted_iota(jnp.int32, (HEADS * rows, 16), 1)
        block_allowed6 = (col_iota6 <= row_iota6) & (col_iota6 < block)

        for item in rope_copies:
            item.wait()
        anchor_rope = jnp.stack([_select_rows(rope_blk[0, j], anchor_position[j] % 8, rows) for j in range(R)])
        cos_q, sin_q, cos_kv, sin_kv = _rope_rows(_bf16(anchor_rope.reshape(T, 2 * c.head_dim)), c.head_dim, HEADS)
        new_rope = jnp.stack([_select_rows(rope_blk[1, j], new_position[j] % 8, rows) for j in range(R)])
        _, _, cos_new, sin_new = _rope_rows(_bf16(new_rope.reshape(T, 2 * c.head_dim)), c.head_dim, HEADS)

        receive_anchor_rows()
        mask_row = _f32(small["mask_embed"][...])
        x_row = jax.lax.broadcasted_iota(jnp.int32, (rows, hidden), 0)
        for j in range(R):  # the block rows: anchor, then mask tokens
            x_ref[pl.ds(j * rows, rows)] = _bf16(jnp.where(x_row == 0, unpack(bcast_buf[j], 1, hidden), mask_row))

        def kv_rows(features_bf16, layer, cos32, sin32):
            kv = _bf16(_dot(features_bf16, kv_buf[...]))
            sumsq = _grouped_sumsq(_f32(kv), small["kv_ones"][...])
            lane_index = jax.lax.broadcasted_iota(jnp.int32, kv.shape, 1)
            normed = _f32(kv) * jax.lax.rsqrt(sumsq * (1.0 / c.head_dim) + eps)
            k_scaled = _bf16(_f32(_bf16(normed)) * _f32(small["kvnorm"][layer]))
            kv = jnp.where(lane_index < c.head_dim, k_scaled, kv)
            return _rope(kv, small["rot_kv"][...], cos32, sin32)

        def place_heads(outs):
            """Each head's output rows ``outs[head]`` ``[n, 128]`` (value lanes 64..127) into its query lanes."""
            attended = jnp.zeros((outs[0].shape[0], q_width), jnp.float32)
            for head in range(HEADS):
                attended = attended + _dot(_bf16(outs[head]), small["head_place"][head])
            return attended

        def visit_steps(j, b, layer, jp, q_rows, new_rows):
            """Request ``j`` (traced) of ``layer`` on ring buffer ``b``, a step at each ``next``: the waits; new
            rows in and the scores; the softmax and value products; slabs out and the slice ``ring_buffers`` visits on
            in, yielding the result. With ``batched_head_dots`` ``q_rows`` is the request's selected head rows ``[6
            rows, 128]`` and the result its unplaced head outputs ``[6 rows, 128]`` (FP32)."""
            pump()
            ring_in(j, layer, b).wait()

            def wait_slabs():
                for i in range(4 if fp8 else 2):  # FP8: two new-row tiles, two scale tiles
                    slab_out(b, i).wait()

            if layer > 0 or (isinstance(jp, int) and 2 * jp >= ring_buffers):
                wait_slabs()
            elif not isinstance(jp, int):
                pl.when(2 * jp >= ring_buffers)(wait_slabs)
            yield
            base = scalars[first + j]  # the verify step's first position
            slots = [(base + k) % window for k in range(block)]
            # _commit_slabs writes only the new rows' tiles: a slab's other rows stay the ring's own.
            span = tile_rows if new_row_tiles else slab_height
            starts = [pl.multiple_of(slots[k] // span * span, span) for k in (0, block - 1)]
            scale_starts = [pl.multiple_of(window + slots[k] // RING_FP8_TILE_SLOTS * RING_FP8_TILE_ROWS,
                                           RING_FP8_TILE_ROWS) for k in (0, block - 1)] if fp8 else []
            if fp8:
                values, k_scale, v_scale = quantize_rows_fp8(_f32(new_rows[:block]))
                values = values.astype(jnp.float32)
                for i, slab_start in enumerate(starts):
                    slab_ref = ring_vmem.at[b, pl.ds(slab_start, span)]
                    slab = _merge_fp8_rows(slab_ref[...], slab_start, slots, values)
                    slab_ref[...] = slab
                    slab_buf[b, i] = slab
                for i, start in enumerate(scale_starts):
                    tile_ref = ring_vmem.at[b, pl.ds(start, RING_FP8_TILE_ROWS)]
                    tile = _merge_fp8_scales(tile_ref[...], slots[0 if i == 0 else block - 1] // RING_FP8_TILE_SLOTS,
                                             slots, k_scale, v_scale)
                    tile_ref[...] = tile
                    slab_buf[b, 2 + i] = tile
            for i, slab_start in enumerate([] if fp8 else starts):
                slab_ref = ring_vmem.at[b, pl.ds(slab_start, span)]
                slab = slab_ref[...]
                slab_rows = jax.lax.broadcasted_iota(jnp.int32, slab.shape, 0) + slab_start
                for k in range(block):
                    slab = jnp.where(slab_rows == slots[k], _bf16(new_rows[k:k + 1]), slab)
                slab_ref[...] = slab
                slab_buf[b, i] = slab
            if fp8:
                ring_tile = _ring_tile_bf16(ring_vmem[b, pl.ds(0, window)])
                k_scales, v_scales = _ring_scale_vectors(ring_vmem[b, pl.ds(window, RING_FP8_SCALE_ROWS)], window)
            else:
                ring_tile = ring_vmem[b]
            if batched_head_dots:
                heads_q = _bf16(q_rows)
            else:
                heads_q = jnp.concatenate(  # [6 rows, 128]
                    [_bf16(_dot(_bf16(q_rows), small["head_select"][head])) for head in range(HEADS)], axis=0)
            block_tile = blk_ref[j]
            mask_rows = allowed_ref[pl.ds(pl.multiple_of(j // 8 * 8, 8), 8)]  # the aligned 8 rows holding row j
            mask_row = jnp.sum(jnp.where(jax.lax.broadcasted_iota(jnp.int32, mask_rows.shape, 0) == j % 8, mask_rows, 0),
                               axis=0, keepdims=True)
            s_ctx = _attention_scores(heads_q, ring_tile) * scale
            if fp8:
                s_ctx = s_ctx * k_scales
            s_blk = _attention_scores(heads_q, block_tile) * scale
            yield
            s_ctx = jnp.where(mask_row != 0, s_ctx, NEG)
            s_blk = jnp.where(block_allowed6, s_blk, NEG)
            maximum = jnp.maximum(jnp.max(s_ctx, axis=1, keepdims=True), jnp.max(s_blk, axis=1, keepdims=True))
            p_ctx = jnp.exp(s_ctx - maximum)
            p_blk = jnp.exp(s_blk - maximum)
            denominator = jnp.sum(p_ctx, axis=1, keepdims=True) + jnp.sum(p_blk, axis=1, keepdims=True)
            inverse = 1.0 / denominator
            p_values = p_ctx * inverse * v_scales if fp8 else p_ctx * inverse
            out = _dot(_bf16(p_values), ring_tile) + _dot(_bf16(p_blk * inverse), block_tile)
            if batched_head_dots:
                attended_j = out
            else:
                attended_j = place_heads([out[head * rows:(head + 1) * rows] for head in range(HEADS)])
            yield
            for i, slab_start in enumerate(starts):
                in_slab = new_row_tiles and not ring_in_place
                slab_out(b, i, j, layer, pl.multiple_of(slab_start % slab_height, span) if in_slab else slab_start).start()
            for i, start in enumerate(scale_starts):  # FP8: the new slots' scale tiles
                slab_out(b, 2 + i, j, layer, start).start()
            if layer + 1 < layers:
                # The buffer's next visit: ring_buffers requests on, else the next layer's request of this buffer.
                wrap = j + ring_buffers >= R
                again = j % 2 if ring_buffers == 2 else j + ring_buffers - R
                ring_in(jnp.where(wrap, again, j + ring_buffers), layer + jnp.where(wrap, 1, 0), b).start()
            else:
                @pl.when(j + ring_buffers < R)
                def _():
                    ring_in(j + ring_buffers, layer, b).start()
            yield attended_j

        def visit(*args):
            steps = visit_steps(*args)
            for _ in range(3):
                next(steps)
            return next(steps)

        def visit_pair(first_args, second_args):
            """Two visits on two buffers, each step of the first before the same step of the second; without
            ``scores_first`` a visit's scores and its softmax and value products are one step."""
            pair_steps = (visit_steps(*first_args), visit_steps(*second_args))
            for count in (1, 1, 1) if scores_first else (1, 2):  # steps a visit takes before the other's turn
                for steps in pair_steps:
                    for _ in range(count):
                        next(steps)
            return tuple(next(steps) for steps in pair_steps)

        slot0_bias = [None]
        late_bias = commit is not None or lent_projections or late_slot0_bias

        def w1_rows_for(tokens, slot):
            return jnp.concatenate(
                [_bf16(_select_rows(_f32(w1_blk[slot, j]), tokens[j] % 16, 1)) for j in range(R)], axis=0
            )

        def compute_slot0_bias():
            for item in w1_drain(0):
                item.wait()
            w2t_copy.wait()
            slot0_bias[0] = _dot(w1_rows_for(anchor_token, 0), w2t_buf[...])  # [R, 10240]

        # pair_lm: the head streams this group's vocabulary half (TP32 shard grank + 16 group) only
        lm_base = group * SHARD_VOCAB if pair_lm else 0
        lm_chunks = LM_CHUNKS // 2 if pair_lm else LM_CHUNKS

        # Without lm_ring, the LM head's chunk buffers: gate and up, then q at lm_q_buffer (idle after the last layer's
        # queries) and down at lm_down_buffer (its two lent chunk slots are one LM chunk's bytes).
        lm_buffers, lm_sems = (gate_buf, up_buf), (5, 6)
        if lm_q_buffer:
            lm_buffers, lm_sems = (*lm_buffers, q_buf.at[:, pl.ds(0, LM_CHUNK)]), (*lm_sems, layer_sems["q"])
        if lm_down_buffer:
            lm_buffers = (*lm_buffers, pool_alias.view(down_buf, (hidden, LM_CHUNK), jnp.bfloat16))
            lm_sems = (*lm_sems, layer_sems["down"])

        def chunk_copy(chunk):  # LM head chunk ``chunk`` (of the streamed columns) into its slot
            column = pl.multiple_of(lm_base + chunk * LM_CHUNK, LM_CHUNK) if pair_lm else chunk * LM_CHUNK
            columns = weights["lm_head"].at[:, pl.ds(column, LM_CHUNK)]
            if lm_ring:
                slot = chunk % lm_slot_count
                return weight_copy(columns, lm_slots[slot], dma_sems.at[SEM_LM + slot])
            buffer, sem = lm_buffers[chunk % len(lm_buffers)], lm_sems[chunk % len(lm_buffers)]
            if not lm_chunk_pieces:
                return weight_copy(columns, buffer, dma_sems.at[sem])
            piece = hidden // LM_CHUNK_PIECES
            return _CopyGroup([(copy(columns.at[pl.ds(p * piece, piece)], buffer.at[pl.ds(p * piece, piece)], sem), None)
                               for p in range(LM_CHUNK_PIECES)])

        lm_copies = {}  # lm_ring: each slot's first chunk, started as the last layer frees the slot

        def lm_preload(slot):
            lm_copies[slot] = chunk_copy(slot)
            lm_copies[slot].start()

        # Without lm_ring: each buffer's first chunk (started in the last layer at early_lm_chunks).
        chunk_copies = [] if lm_ring else [chunk_copy(chunk) for chunk in range(len(lm_buffers))]

        pending["kv"].wait()
        pending["kv"] = None
        newkv_buf[...] = _f32(kv_rows(ctx_ref[...], 0, cos_new, sin_new))

        # ---------------- layers ----------------
        for layer in range(layers):
            phase("g_qkv")
            norm_rows(x_ref, small["ln1"][layer], h_ref)
            block_kv = kv_rows(h_ref[...], layer, cos_kv, sin_kv)
            if layer + 1 < layers:
                pending["kv"] = layer_copy("kv", layer + 1)
                pending["kv"].start()
            pending["q"].wait()
            q = _bf16(_dot(h_ref[...], q_buf[...]))  # [T, 384]
            if mlp_lead:  # q_buf takes the first gate quarter; the next q weight loads after the MLP
                refill_quarter("gate", 4 * layer)
            elif lent_mlp_quarters:  # the q buffer is the up weight's second slot until the MLP's end
                lent_quarters["up"][1] = lent_quarter_copy("up", layer, 1)
                lent_quarters["up"][1].start()
            elif layer + 1 < layers:
                pending["q"] = layer_copy("q", layer + 1)
                pending["q"].start()
            elif early_lm_chunks and lm_q_buffer:
                chunk_copies[2].start()
            elif lm_ring:
                lm_preload(0)
            sumsq = _grouped_sumsq(_f32(q), small["head_ones"][...])
            normed = _f32(q) * jax.lax.rsqrt(sumsq * (1.0 / c.head_dim) + eps)
            q = _bf16(_f32(_bf16(normed)) * _f32(small["qnorm"][layer]))
            q = _rope(q, small["rot_q"][...], cos_q, sin_q)

            phase("g_attend")
            if batched_head_dots:
                for head in range(HEADS):
                    heads_ref[head] = _f32(_bf16(_dot(q, small["head_select"][head])))
            else:
                q_ref[...] = _f32(q)
            blk_ref[...] = jnp.pad(block_kv.reshape(R, rows, kv_width), ((0, 0), (0, 16 - rows), (0, 0)))

            def request_queries(start, count):
                """Rows ``start .. start + count`` of the queries (head-major per request when batched)."""
                if not batched_head_dots:
                    return q_ref[pl.ds(start, count)]
                return [heads_ref[head, pl.ds(start, count)] for head in range(HEADS)]

            def heads_of(queries, lo, hi):  # one request's rows lo .. hi of request_queries' value
                if not batched_head_dots:
                    return queries[lo:hi]
                return jnp.concatenate([head_rows[lo:hi] for head_rows in queries], axis=0)

            def store_outputs(start, count, outputs):
                """The attention outputs of rows ``start .. start + count`` (``outputs`` one per request)."""
                if not batched_head_dots:
                    att_ref[pl.ds(start, count)] = jnp.concatenate(outputs, axis=0)
                    return
                for head in range(HEADS):
                    outs_ref[head, pl.ds(start, count)] = jnp.concatenate(
                        [out[head * rows:(head + 1) * rows] for out in outputs], axis=0)

            def pair(jp, carry, layer=layer):
                start = pl.multiple_of(jp * 2 * rows, 2 * rows)  # 8-row aligned: the pair's rows in the FP32 refs
                q8, new8 = request_queries(start, 2 * rows), newkv_buf[pl.ds(start, 2 * rows)]
                b = 0 if ring_buffers == 2 else jax.lax.rem(2 * jp, ring_buffers)
                first_args = (2 * jp, b, layer, jp, heads_of(q8, 0, rows), new8[:rows])
                second_args = (2 * jp + 1, b + 1, layer, jp, heads_of(q8, rows, 2 * rows), new8[rows:])
                if paired_visits:
                    first_rows, second_rows = visit_pair(first_args, second_args)
                else:
                    first_rows, second_rows = visit(*first_args), visit(*second_args)
                store_outputs(start, 2 * rows, (first_rows, second_rows))
                return carry

            if split_attention:  # the first half's o partials fly under the second half's visits
                half_rows = pl.ds(0, T // 2)
                jax.lax.fori_loop(0, R // 4, pair, 0)
                phase("g_o")
                pending["o"].wait()
                copies = []
                first_half = _bf16(place_heads([outs_ref[head, half_rows] for head in range(HEADS)]))
                own = all_reduce_start_half(first_half, o_buf, "o", 0, copies, None)
                phase("g_attend")
                jax.lax.fori_loop(R // 4, R // 2, pair, 0)
                phase("g_o")
                half_rows = pl.ds(T // 2, T // 2)
                second_half = _bf16(place_heads([outs_ref[head, half_rows] for head in range(HEADS)]))
                handles = (all_reduce_start_half(second_half, o_buf, "o", 1, copies, own), copies, [], 0)
            elif R // 2:
                jax.lax.fori_loop(0, R // 2, pair, 0)
            if R % 2:  # the last request alone, on buffer 0 (its rows start 8-row aligned)
                start = (R - 1) * rows
                last = visit(R - 1, 0, layer, R // 2, heads_of(request_queries(start, rows), 0, rows),
                             newkv_buf[pl.ds(start, rows)])
                store_outputs(start, rows, (last,))
            if not split_attention:  # (else each half was projected and sent above)
                if batched_head_dots:
                    attended = _bf16(place_heads([outs_ref[head] for head in range(HEADS)]))
                else:
                    attended = _bf16(att_ref[...])

                phase("g_o")
                pending["o"].wait()
                handles = all_reduce_start(attended, o_buf, 0, weights["o"].at[layer], layer_sems["o"], "o")
            if mlp_lead:  # o_buf takes the first up quarter; the next o weight loads after the MLP
                refill_quarter("up", 4 * layer)
            elif lent_mlp_quarters:  # the o chunks are read: the logits buffer is the gate weight's second slot
                lent_quarters["gate"][1] = lent_quarter_copy("gate", layer, 1)
                lent_quarters["gate"][1].start()
            elif layer + 1 < layers:
                pending["o"] = layer_copy("o", layer + 1)
                pending["o"].start()
            elif lm_ring:
                lm_preload(1)
            if layer == 0 and not late_bias:
                compute_slot0_bias()
            all_reduce_finish(handles, 0, x_ref)

            phase("g_mlp")
            norm_rows(x_ref, small["ln2"][layer], h_ref)
            activations = []
            if lent_mlp_quarters:
                for half in range(4):
                    slot = half % 2
                    lent_quarters["gate"][slot].wait()
                    lent_quarters["up"][slot].wait()  # both first: the two products share a region, one MXU each
                    gate = _bf16(_dot(h_ref[...], lent_slots["gate"][slot][...]))  # [T, 256] (zero padding channels)
                    up = _bf16(_dot(h_ref[...], lent_slots["up"][slot][...]))
                    refill_lent_quarter("gate", layer, half)
                    refill_lent_quarter("up", layer, half)
                    gate32 = _f32(gate)
                    activations.append(_bf16(_f32(_bf16(gate32 * jax.nn.sigmoid(gate32))) * _f32(up)))
                    pump()
            else:
                for half in range(4):
                    quarter = 4 * layer + half
                    ahead = next_in_slot(quarter)  # the quarter this slot takes next
                    next_quarter = ahead is not None
                    quarters["gate"].pop(quarter).wait()
                    if paired_mlp_dots:
                        quarters["up"].pop(quarter).wait()
                    gate = _bf16(_dot(h_ref[...], quarter_ref("gate", quarter)[...]))  # [T, 256] (zero padding channels)
                    eager_gate = eager_mlp_refills and not paired_mlp_dots
                    if next_quarter and eager_gate:  # streams under the up quarter's wait
                        refill_quarter("gate", ahead)
                    elif not next_quarter and early_lm_chunks:
                        chunk_copies[0].start()
                    if not paired_mlp_dots:
                        quarters["up"].pop(quarter).wait()
                    up = _bf16(_dot(h_ref[...], quarter_ref("up", quarter)[...]))
                    if not next_quarter and early_lm_chunks:
                        chunk_copies[1].start()
                    if next_quarter:
                        if not eager_gate:
                            refill_quarter("gate", ahead)
                        refill_quarter("up", ahead)
                    gate32 = _f32(gate)
                    activations.append(_bf16(_f32(_bf16(gate32 * jax.nn.sigmoid(gate32))) * _f32(up)))
                    pump()
            activation = jnp.concatenate(activations, axis=1)  # [T, 1024]
            if lm_ring and layer + 1 == layers:  # the MLP quarter slots are read (with mlp_lead also q_buf and o_buf)
                for slot in range(0 if mlp_lead else 2, 2 + 2 * mlp_slots):
                    lm_preload(slot)
            phase("g_down")
            pending["down"].wait()
            handles = all_reduce_start(activation, down_buf, 0, weights["down"].at[layer], layer_sems["down"], "down")
            if lm_ring and layer + 1 == layers:  # down_buf is read
                for slot in range(2 + 2 * mlp_slots, lm_slot_count):
                    lm_preload(slot)
            if layer + 1 < layers:
                for name in ("q", "o", "down") if mlp_lead else ("down",):
                    pending[name] = layer_copy(name, layer + 1)
                    pending[name].start()
                pending["kv"].wait()
                pending["kv"] = None
                newkv_buf[...] = _f32(kv_rows(ctx_ref[...], layer + 1, cos_new, sin_new))
            elif lent_projections:  # the last chunks are read: the w2t buffer takes the w2t weight
                if lm_down_buffer:  # and the down buffer its LM chunk, first: the LM head reads it before w2t
                    chunk_copies[3].start()
                w2t_copy.start()
            all_reduce_finish(handles, 0, x_ref)

        # ---------------- LM head (10240 vocabulary rows: TP32 shards i, i + 16) ----------------
        phase("g_lm")
        norm_rows(x_ref, small["final_norm"][...], h_ref)
        twin = rank ^ GROUP if pair_lm else None
        if pair_lm:  # this rank's normed rows into the twin's second T rows; the twin's into this rank's
            twin_rows = remote(pair_rows.at[pl.ds(0, T)], pair_rows.at[pl.ds(T, T)], SEM_PAIR_H, twin)
            twin_rows.start()
        lm_rows = pair_rows if pair_lm else h_ref
        group_width = lm_dot_group * LM_CHUNK

        def twin_logits(index):  # dot group ``index``'s twin-row logits, staged, into the twin's half-``group`` rows
            slot = index % PAIR_LM_SEND_SLOTS
            columns = pl.ds(index * group_width, group_width)
            return remote(pair_send.at[slot], logits_vmem.at[pl.ds(pl.multiple_of(group * T, 8), T), columns],
                          SEM_PAIR_LOGITS + slot, twin)

        logits_sends = []

        if lm_ring:  # the slots, each holding its first chunk or loading it (lm_preload)
            chunk_buffers, chunk_slots = lm_slots, lm_slot_count
            chunk_copies = [lm_copies[slot] for slot in range(lm_slot_count)]
        else:  # lm_buffers' copies (chunk_copies), started here unless early_lm_chunks started them
            chunk_buffers, chunk_slots = lm_buffers, len(lm_buffers)
            if not early_lm_chunks:
                for item in chunk_copies:
                    item.start()
        per_half = SHARD_VOCAB // LM_CHUNK
        dot_group = lm_dot_group
        if dot_group > chunk_slots:
            raise ValueError("the draft's LM head dot group needs a chunk slot for each of its chunks")
        for start in range(0, lm_chunks, dot_group):
            chunks = range(start, min(start + dot_group, lm_chunks))
            for chunk in chunks:
                if commit is not None:  # w2t_buf's VMEM goes back to the w2t weight once the commit is done
                    commit.pump()
                    commit.release(w2t_copy.start)
                chunk_copies[chunk % chunk_slots].wait()
            if pair_lm and start == 0:
                wait_remote(twin_rows, SEM_PAIR_H, pair_rows.at[pl.ds(T, T)], send=False)
            logits = [_f32(_bf16(_dot(lm_rows[...], chunk_buffers[chunk % chunk_slots][...]))) for chunk in chunks]
            for chunk in chunks:
                if chunk + chunk_slots < lm_chunks:
                    chunk_copies[chunk % chunk_slots] = chunk_copy(chunk + chunk_slots)
                    chunk_copies[chunk % chunk_slots].start()
            if pair_lm:  # this group's half: own rows here, the twin's rows to the twin
                index = start // dot_group
                if index >= PAIR_LM_SEND_SLOTS:
                    logits_sends[index - PAIR_LM_SEND_SLOTS].wait_send()
                for k, chunk_logits in enumerate(logits):
                    column = (start + k) * LM_CHUNK
                    logits_vmem[pl.ds(pl.multiple_of(group * T, 8), T), pl.ds(column, LM_CHUNK)] = chunk_logits[:T]
                    pair_send[index % PAIR_LM_SEND_SLOTS, :, pl.ds(k * LM_CHUNK, LM_CHUNK)] = chunk_logits[T:]
                logits_sends.append(twin_logits(index))
                logits_sends[-1].start()
            else:
                for chunk, chunk_logits in zip(chunks, logits, strict=True):
                    half, column = chunk // per_half, (chunk % per_half) * LM_CHUNK
                    logits_vmem[pl.ds(half * T, T), pl.ds(column, LM_CHUNK)] = chunk_logits
        for index in range(len(logits_sends)):  # the twin's half of this rank's rows
            wait_remote(twin_logits(index), SEM_PAIR_LOGITS + index % PAIR_LM_SEND_SLOTS, pair_send.at[0], send=False)

        # ---------------- Markov sampling (greedy) ----------------
        phase("g_markov")
        tokens = tokens_v[...]
        token_lane = jax.lax.broadcasted_iota(jnp.int32, (R, 128), 1)
        vocab_lane = jax.lax.broadcasted_iota(jnp.int32, (1, VOCAB), 1)
        # Local row l is TP32 shard grank + 16 (l // 5120): global ids increase with l.
        global_of = (grank + GROUP * (vocab_lane // SHARD_VOCAB)) * SHARD_VOCAB + vocab_lane % SHARD_VOCAB
        previous = anchor_token
        if commit is not None:
            commit.finish(w2t_copy.start)
        if late_bias:
            compute_slot0_bias()
        for slot in range(block):
            if slot == 0:
                bias = slot0_bias[0]
            else:
                for item in w1_drain(slot % 2):
                    item.wait()
                bias = _dot(w1_rows_for(previous, slot % 2), w2t_buf[...])
            scores = jnp.concatenate(
                [jnp.concatenate([logits_vmem[pl.ds(half * T + j * rows + slot, 1), :] for half in range(2)], axis=1)
                 for j in range(R)], axis=0
            ) + bias  # [R, 10240]
            best_value = jnp.max(scores, axis=1, keepdims=True)
            best_local = jnp.min(jnp.where(scores == best_value, vocab_lane, VOCAB), axis=1, keepdims=True)
            global_id = jnp.sum(jnp.where(vocab_lane == best_local, global_of, 0), axis=1, keepdims=True)
            row = jnp.where(token_lane == 0, jax.lax.bitcast_convert_type(best_value, jnp.int32),
                            jnp.where(token_lane == 1, global_id, 0))
            gathered = group_exchange(row, slot % 2)  # [16, R, 128]
            maxima = jax.lax.bitcast_convert_type(gathered[:, :, 0:1], jnp.float32)
            ids = gathered[:, :, 1:2]
            best = jnp.max(maxima, axis=0, keepdims=True)
            token = jnp.min(jnp.where(maxima == best, ids, jnp.iinfo(jnp.int32).max), axis=0)  # [R, 1]: lowest id
            tokens = jnp.where(token_lane == OUT_DRAFTS + slot, token, tokens)
            previous = token[:, 0]
            if slot + 1 < block:
                start_w1(previous, (slot + 1) % 2)
        tokens_v[...] = tokens

        phase("g_out")
        tokens_copy = tpu.make_async_copy(tokens_v, tokens_out.at[group], small_sems.at[0])
        tokens_copy.start()
        tokens_twin = remote(tokens_v, tokens_out.at[group], SEM_TWIN, rank ^ GROUP)
        tokens_twin.start()
        if late_anchor_sends:
            for j in range(R):
                @pl.when(grank == owner[j])
                def wait_anchor_sends(j=j):
                    for item in anchor_sends(j):
                        item.wait_send()
        for b in range(min(R, ring_buffers)):
            for i in range(4 if fp8 else 2):
                slab_out(b, i).wait()
        tokens_copy.wait()
        positions_copy.wait()
        tokens_twin.wait()
        positions_twin.wait()
        if pair_lm:
            twin_rows.wait_send()
            for item in logits_sends[-PAIR_LM_SEND_SLOTS:]:
                item.wait_send()
        phase(None)

    return body, (R, rows, T, TT, DMA_SEMS)


def _small_shape(c: DraftConfig, name: str):
    layers, hidden, hd = c.layers, c.hidden, c.head_dim
    return {
        "ln1": ((layers, 1, hidden), jnp.bfloat16), "ln2": ((layers, 1, hidden), jnp.bfloat16),
        "qnorm": ((layers, 1, HEADS * hd), jnp.bfloat16), "kvnorm": ((layers, 1, 2 * hd), jnp.bfloat16),
        "hidden_norm": ((1, hidden), jnp.bfloat16), "final_norm": ((1, hidden), jnp.bfloat16),
        "mask_embed": ((1, hidden), jnp.bfloat16),
        "rot_q": ((HEADS * hd, HEADS * hd), jnp.bfloat16), "rot_kv": ((2 * hd, 2 * hd), jnp.bfloat16),
        "head_ones": ((HEADS * hd, HEADS * hd), jnp.bfloat16), "kv_ones": ((2 * hd, 2 * hd), jnp.bfloat16),
        "head_select": ((HEADS, HEADS * hd, 2 * hd), jnp.bfloat16),
        "head_place": ((HEADS, 2 * hd, HEADS * hd), jnp.bfloat16),
    }[name]


def _commit_slabs(scalars, slabs, cache, block: int):
    """(inside the draft's shard_map) This rank's group's new rows into ``cache [RT, layers, window, 128]`` in place,
    from the new-row slabs ``slabs [R, layers, 2, rows, 128]`` (as the kernel's ``slab_outputs``): request ``j``'s two
    slabs are the ring's slabs of its first and last new rows with the new rows written in (one slab twice when they
    share it). Only the ``SLAB_COMMIT_ROWS``-row tiles holding new rows are written, every layer in one copy: the
    slabs' other rows are the ring's own."""
    R, slab_rows = slabs.shape[0], slabs.shape[3]
    window = cache.shape[2]
    if block > SLAB_COMMIT_ROWS or window % SLAB_COMMIT_ROWS or slab_rows % SLAB_COMMIT_ROWS:
        raise ValueError(f"the slab commit writes a block's rows in two {SLAB_COMMIT_ROWS}-row tiles")

    def body(scalars_ref, slabs_ref, cache_in, cache_out, semaphore):
        first = jax.lax.axis_index("tp") // GROUP * R

        def tile_start(j, i):  # the tile of request j's first (i = 0) or last (i = 1) new row
            slot = (scalars_ref[first + j] + (block - 1) * i) % window
            return slot // SLAB_COMMIT_ROWS * SLAB_COMMIT_ROWS

        def tile_copy(j, i):
            start = tile_start(j, i)
            rows = pl.ds(pl.multiple_of(start % slab_rows, SLAB_COMMIT_ROWS), SLAB_COMMIT_ROWS)
            return tpu.make_async_copy(slabs_ref.at[j, :, i, rows],
                                       cache_out.at[first + j, :, pl.ds(pl.multiple_of(start, SLAB_COMMIT_ROWS),
                                                                         SLAB_COMMIT_ROWS)],
                                       semaphore.at[0])

        def two_tiles(j):
            return tile_start(j, 0) != tile_start(j, 1)

        @pl.loop(0, R)
        def issue(j):
            tile_copy(j, 0).start()
            pl.when(two_tiles(j))(lambda: tile_copy(j, 1).start())

        @pl.loop(0, R)
        def retire(j):
            tile_copy(j, 0).wait()
            pl.when(two_tiles(j))(lambda: tile_copy(j, 1).wait())

    return pl.pallas_call(
        body,
        name="dspark_dp2_slab_commit",
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=tpu.HBM)] * 2,
            out_specs=pl.BlockSpec(memory_space=tpu.HBM),
            scratch_shapes=(tpu.SemaphoreType.DMA((1,)),),
        ),
        input_output_aliases={2: 0},
    )(scalars, slabs, cache)


def make_control_update(control, mesh, requests: int, block: int, chain_enter: bool = False,
                        runner_rows: int = 0, carry_bank: int = 0):
    """``draft._batched_fn``'s control updates after the DP2 draft (greedy, one call for all ``requests``, ``block``
    verify rows each) as one scalar kernel instead of a chain of small XLA ops: ``(vectors [RT, 128], ids, state)
    -> (emitted [RT, ROWS], state)``. Request ``j`` emits its accepted drafts' verify tokens, its bonus token, then
    -1; slot banks take each request's bonus token, next position and accepted entry (the last request of a slot
    wins, as padding requests share slot 0); live requests' reset flags clear. The same values. ``chain_enter``:
    ``(vectors, ids, state, modes) -> (emitted, state, next ids, next packet)``, also :func:`make_enter_operand`'s
    outputs of the updated state, ``vectors`` and ``modes``: the next step's verify operand while its plan, modes
    and draft vectors stay the same. ``runner_rows``: a last operand ``index [runner_rows]`` (each runner row's
    request, ``RT`` a -1 row), and the tokens come in those rows, ``[runner_rows, ROWS]``, as
    ``concatenate((emitted, -1 row))[index]`` gathers them (a negative index wraps once, then clamps).
    ``carry_bank`` (``decode_ops.PendingCarry``'s: the KDA slots a DP group): a last output, each rank's ``[targets |
    sources]`` of the verify's carried KDA commit (``[32, 2 RT]``, rank-sharded) from its DP group's slots and accepted
    counts, as ``DecodeOps._finish_verify`` builds them from the verify's decisions."""
    from jax.sharding import PartitionSpec as P

    R, k, total = requests, block, requests * block
    slots, plan_start, fields = control.slots, control.plan_start, control.FIELDS
    missing = np.iinfo(np.int32).min  # jnp.take_along_axis's fill for an out-of-range entry
    if chain_enter and k - 1 > control.BANK:
        raise ValueError("a verify of more drafts than the bank's entries")

    take = runner_rows > 0
    enter_sizes = _enter_operand_sizes(control, R, k, True) if chain_enter else ()

    def body(vectors, ids, state_in, *refs):
        extra, refs = refs[: chain_enter + take], refs[chain_enter + take :]
        modes, index = extra[0] if chain_enter else None, extra[-1] if take else None
        emitted, state_out, *outputs, state, semaphore = refs
        enter_out, tokens = outputs[: len(enter_sizes)], outputs[len(enter_sizes) : len(enter_sizes) + take]
        carried = outputs[len(enter_sizes) + take :]
        copy_in = tpu.make_async_copy(state_in, state, semaphore.at[0])
        copy_in.start()
        copy_in.wait()

        @pl.loop(0, R)
        def request(j):
            accepted, bonus = vectors[j, OUT_COUNT], vectors[j, OUT_BONUS]
            for row in range(ROWS):
                token = ids[j * k + min(row + 1, k - 1)]
                emitted[row, j] = jnp.where(row < accepted, token, jnp.where(row == accepted, bonus, -1))
            entry = jnp.where(accepted < 0, accepted + k, accepted)
            entry_id = ids[3 * total + j * k + jnp.clip(entry, 0, k - 1)]
            plan = plan_start + j * fields
            slot = state[plan + control.SLOT]

            @pl.when((slot >= 0) & (slot < slots))
            def bank():
                state[slot] = bonus
                state[slots + slot] = ids[total + j * k] + accepted + 1
                state[2 * slots + slot] = jnp.where((entry >= 0) & (entry < k), entry_id, missing)

            @pl.when(slot != 0)
            def consumed():
                state[plan + control.RESET] = 0

        copy_out = tpu.make_async_copy(state, state_out, semaphore.at[0])
        copy_out.start()
        if chain_enter:
            _store_enter_operand(control, R, k, state, vectors, modes, enter_out)
        if take:
            @pl.loop(0, runner_rows)
            def runner_row(i):
                j = jnp.clip(jnp.where(index[i] < 0, index[i] + R + 1, index[i]), 0, R)
                for row in range(ROWS):
                    tokens[0][row, i] = jnp.where(j == R, -1, emitted[row, jnp.minimum(j, R - 1)])
        if carry_bank:  # this rank's group's requests: post-state row q k + accepted, bank entries s (+ bank)
            group, share = jax.lax.axis_index("tp") // GROUP, R // 2

            @pl.loop(0, share)
            def carried_row(q):
                j = group * share + q
                own = ids[2 * total + j * k]
                row = q * k + jnp.where(own == 0, k - 1, vectors[j, OUT_COUNT])
                local = jnp.where(own == 0, 0, own - group * (carry_bank - 1))
                for offset, value in ((0, local), (share, local + carry_bank), (2 * share, row),
                                      (3 * share, row + share * k)):
                    carried[0][offset + q] = value
        copy_out.wait()

    smem, hbm = pl.BlockSpec(memory_space=tpu.SMEM), pl.BlockSpec(memory_space=tpu.HBM)
    update = pl.pallas_call(
        body,
        name="dspark_dp2_control_update",
        # Emitted rows major: the op returns them transposed, the request axis minor.
        out_shape=(jax.ShapeDtypeStruct((ROWS, R), jnp.int32), jax.ShapeDtypeStruct((control.size,), jnp.int32))
        + tuple(jax.ShapeDtypeStruct((n,), jnp.int32) for n in enter_sizes)
        + ((jax.ShapeDtypeStruct((ROWS, runner_rows), jnp.int32),) if take else ())
        + ((jax.ShapeDtypeStruct((2 * R,), jnp.int32),) if carry_bank else ()),
        in_specs=[smem, smem, hbm] + [smem] * (chain_enter + take),
        out_specs=[smem, hbm] + [smem] * (len(enter_sizes) + take + bool(carry_bank)),
        scratch_shapes=(tpu.SMEM((control.size,), jnp.int32), tpu.SemaphoreType.DMA((1,))),
    )

    def control_update(vectors, ids, state, *extra):
        emitted, state, *enter = update(vectors, ids, state, *extra)
        carried = ()
        if carry_bank:
            *enter, rows = enter
            carried = (rows[None],)
        if take:
            *enter, emitted = enter
        return emitted.T, state, *enter, *carried

    operands = 3 + chain_enter + take
    return jax.shard_map(control_update, mesh=mesh, in_specs=(P(),) * operands,
                         out_specs=(P(),) * (2 + len(enter_sizes)) + (P("tp"),) * bool(carry_bank),
                         check_vma=False)


def _enter_operand_sizes(control, requests: int, block: int, packet: bool) -> tuple[int, ...]:
    """The lengths of :func:`make_enter_operand`'s outputs."""
    ids_size = 4 * requests * block + requests * control.pages
    return (ids_size,) + ((ids_size + requests * (control.FIELDS + 1),) if packet else ())


def _store_enter_operand(control, requests: int, block: int, state, vectors, modes, outputs):
    """:func:`make_enter_operand`'s kernel body on SMEM refs: ``state`` the control, ``vectors`` ``[R, 128]``,
    ``modes`` ``[R]``, ``outputs`` the ids and, with a second ref, the packet."""
    R, k, total = requests, block, requests * block
    slots, fields, pages, size = control.slots, control.FIELDS, control.pages, control.size
    ids_size = _enter_operand_sizes(control, R, k, False)[0]
    unrolled_table = (R, k) in _config().dspark_enter_unrolled_table_shapes

    def bank(index):
        index = jnp.where(index < 0, index + size, index)
        return state[jnp.clip(index, 0, size - 1)]

    def store(offset, value):
        for out in outputs:
            out[offset] = value

    @pl.loop(0, R)
    def request(j):
        plan = control.plan_start + j * fields
        slot = state[plan + control.SLOT]
        reset = state[plan + control.RESET] != 0
        token = jnp.where(reset, state[plan + control.TOKEN], bank(slot))
        position = jnp.where(reset, state[plan + control.POSITION], bank(slots + slot))
        row = jnp.where(reset, 0, bank(2 * slots + slot))
        drafted = modes[j] != 0
        for t in range(k):
            tokens = token if t == 0 else jnp.where(drafted, vectors[j, OUT_DRAFTS + t - 1], token)
            entry = row if t == 0 else jnp.where(t <= row, t - 1, t)
            for field, value in enumerate((tokens, position + t, slot, entry)):
                store(field * total + j * k + t, value)

        @pl.loop(0, pages, unroll=True if unrolled_table else None)
        def table(p):
            store(4 * total + j * pages + p, state[control.tables_start + j * pages + p])

        if len(outputs) > 1:
            @pl.loop(0, fields)
            def plan_field(f):
                outputs[1][ids_size + j * fields + f] = state[plan + f]

            outputs[1][ids_size + R * fields + j] = modes[j]


def make_enter_operand(control, mesh, requests: int, block: int, packet: bool):
    """``KimiDecoder._enter_batched``'s one-pass verify operand of plan rows 0..requests-1 as one scalar kernel instead
    of ~30 small XLA ops: ``(state, vectors [R, 128], modes [R]) -> ids`` (``[tokens | positions | slots | indices |
    tables]``, ``block`` rows a request), with ``packet`` ``(ids, packet)`` (``[ids | plan rows | modes]``, as
    ``DecodeOps._build_verify_metadata`` builds it). A bank entry is read as jnp indexing gathers it (a negative index
    wraps once, then clamps); integer ops, the same values."""
    from jax.sharding import PartitionSpec as P

    if block - 1 > control.BANK:
        raise ValueError("a verify of more drafts than the bank's entries")

    def body(state, vectors, modes, *outputs):
        _store_enter_operand(control, requests, block, state, vectors, modes, outputs)

    smem = pl.BlockSpec(memory_space=tpu.SMEM)
    shapes = _enter_operand_sizes(control, requests, block, packet)
    enter = pl.pallas_call(
        body,
        name="dspark_dp2_enter_operand",
        out_shape=tuple(jax.ShapeDtypeStruct((n,), jnp.int32) for n in shapes),
        in_specs=[smem, smem, smem],
        out_specs=[smem] * len(shapes),
    )
    return jax.shard_map(lambda *a: tuple(enter(*a)), mesh=mesh, in_specs=(P(), P(), P()),
                         out_specs=(P(),) * len(shapes), check_vma=False)


def make_fused_draft_dp2(c: DraftConfig, mesh, block: int, *, requests: int, eps: float | None = None,
                         commit_states: bool = False, null_period: int | None = None,
                         verify_rows: tuple[int, ...] | None = None):
    """As :func:`dspark.make_fused_draft` (greedy) for ``requests`` over both data groups: ``(weights, cache
    [32, RT, layers, window, 128], positions [1, RT, window], aux, logits [32, RT, 8, 5120], previous [1, RT,
    128], position, forced_count, forced_anchor) -> (vectors [RT, 128], cache, positions [1, RT, window])``.
    ``commit_states``: the call also takes ``(bank, states, rows)`` (``bank`` the recurrent KDA slots ``[32, S,
    ...]``, ``states`` a verify's post-states ``[32, N, ...]``, ``rows [32, 2 RT]`` each rank's targets, then
    sources), writes ``states[sources[i]]`` into ``bank[targets[i]]`` in place (skipping targets ``% null_period
    == 0``) and returns ``bank`` last. At ``draft_row_logits_shapes`` the logits come as the verify rows, ``[32, RT
    block, 5120]``, not padded to 8 rows a request. ``verify_rows`` (``KernelConfig.verify_lm_head_draft_shapes``, row
    logits): the logits operand is the verify's final rows ``[32, RT block, hidden]`` BF16, request row ``i`` at row
    ``verify_rows[i]``, and the call takes ``verify_lm_head`` (each rank's TP32 shard of the target's LM head ``[32,
    hidden, 5120]``) to project them itself, as the verify's logits are projected (``_verify_lm_argmax``)."""
    from jax.sharding import PartitionSpec as P

    if mesh.size != RANKS:
        raise ValueError("the DP2 draft needs the 32-rank mesh")
    if requests % 2 or not 2 <= block <= ROWS or (block > 4 and requests > 16):
        raise ValueError("the DP2 draft takes an even request count, a block of 2..8 (above 4: up to 16 requests)")
    if (requests, block) in _config().draft_row_logits_shapes and block not in (4, ROWS):
        raise ValueError("the DP2 draft takes row logits only for blocks of 4 or 8 rows (its own row count)")
    verify_row_runs = ()
    if verify_rows is not None:
        if (requests, block) not in _config().draft_row_logits_shapes or sorted(verify_rows) != list(
                range(requests * block)):
            raise ValueError("the DP2 draft projects verify rows taken as rows, each row once")
        runs = []  # (row, source, count): consecutive request rows from consecutive stack rows
        for row, source in enumerate(verify_rows):
            if runs and runs[-1][1] + runs[-1][2] == source:
                runs[-1][2] += 1
            else:
                runs.append([row, source, 1])
        verify_row_runs = tuple(tuple(run) for run in runs)
        if any(value % 8 for run in verify_row_runs for value in run):
            raise ValueError("the DP2 draft reads verify rows in whole 8-row tiles")
    eps = c.eps if eps is None else eps
    # A kernel that communicates has its outputs copied out and an aliased operand copied in (the ring cache, every
    # request's window); at these shapes it returns only the new-row slabs and a local kernel writes them.
    slab_outputs = (requests, block) in _config().draft_slab_commit_shapes
    ring_in_place = (requests, block) in _config().draft_ring_in_place_shapes
    fp8 = _config().draft_ring_fp8
    if fp8:  # the FP8 ring's tiles and scales are written in place (no slab commit kernel)
        slab_outputs, ring_in_place = False, True
    whole_projections = (requests, block) in _config().draft_whole_projection_shapes
    eager_mlp_refills = (requests, block) in _config().draft_eager_mlp_refill_shapes
    double_fc = (requests, block) in _config().draft_double_fc_shapes
    row_pair_wires = (requests, block) in _config().draft_row_pair_wire_shapes
    row_logits = (requests, block) in _config().draft_row_logits_shapes
    unchecked = (requests, block) in _config().draft_unchecked_shapes and not _config().bounds_checks
    semaphore_unchecked = unchecked and (requests, block) in _config().draft_semaphore_unchecked_shapes
    batched_head_dots = (requests, block) in _config().draft_batched_head_dot_shapes
    new_row_tiles = (requests, block) in _config().draft_new_row_tile_shapes or fp8
    ring_buffers = DEEP_RING_BUFFERS if (requests, block) in _config().draft_deep_ring_shapes else 2
    late_anchor_sends = (requests, block) in _config().draft_late_anchor_send_shapes
    double_embed_fetch = (requests, block) in _config().draft_double_embed_fetch_shapes
    paired_visits = (requests, block) in _config().draft_paired_visit_shapes
    field_rows = (requests, block) in _config().draft_field_row_argmax_shapes
    lent_projections = (requests, block) in _config().draft_lent_projection_shapes
    split_reductions = (requests, block) in _config().draft_split_reduction_shapes
    split_attention = (requests, block) in _config().draft_split_attention_shapes
    chip_gather = (requests, block) in _config().draft_chip_gather_shapes
    lm_q_buffer = (requests, block) in _config().draft_lm_q_buffer_shapes
    early_lm_chunks = (requests, block) in _config().draft_early_lm_chunk_shapes
    lm_down_buffer = (requests, block) in _config().draft_lm_down_buffer_shapes
    lm_chunk_pieces = (requests, block) in _config().draft_lm_chunk_piece_shapes
    fc_anchor_sends = (requests, block) in _config().draft_fc_anchor_send_shapes
    copies_before_barrier = (requests, block) in _config().draft_copies_before_barrier_shapes
    one_hop_fc = (requests, block) in _config().draft_one_hop_fc_shapes
    two_hop_reductions = (requests, block) in _config().draft_two_hop_reduction_shapes
    late_slot0_bias = (requests, block) in _config().draft_late_slot0_bias_shapes
    split_copies = (requests, block) in _config().draft_split_copy_shapes
    fc_first = (requests, block) in _config().draft_fc_first_shapes
    mlp_slots = MLP_RING_SLOTS if (requests, block) in _config().draft_mlp_ring_shapes else 1
    if (requests, block) in _config().draft_mlp_deep_ring_shapes:
        mlp_slots = MLP_DEEP_RING_SLOTS
    lm_ring = (requests, block) in _config().draft_lm_ring_shapes
    early_weights = (requests, block) in _config().draft_early_weight_shapes
    mlp_lead = (requests, block) in _config().draft_mlp_lead_shapes
    paired_mlp_dots = (requests, block) in _config().draft_paired_mlp_dot_shapes
    grouped_lm_dots = (requests, block) in _config().draft_grouped_lm_dot_shapes
    lm_dot_group = LM_DOT_GROUP if grouped_lm_dots else 1
    projection_dots_first = (requests, block) in _config().draft_projection_dots_first_shapes
    scores_first = (requests, block) in _config().draft_scores_first_shapes
    fc_partial_in_stage = (requests, block) in _config().draft_fc_partial_in_stage_shapes
    pair_lm = (requests, block) in _config().draft_pair_lm_split_shapes
    lent_mlp_quarters = (requests, block) in _config().draft_lent_mlp_quarter_shapes
    if lent_projections and (whole_projections or commit_states):
        raise ValueError("the draft lends its w2t buffer to whole o/down chunks only without whole buffers or the "
                         "state commit")
    if scores_first and not paired_visits:
        raise ValueError("the draft runs a visit pair's scores first only with paired visits")
    if paired_visits and ring_buffers == 2:
        raise ValueError("the draft pairs its visits only with a deep ring (draft_deep_ring_shapes)")
    if new_row_tiles and not (slab_outputs or ring_in_place):
        raise ValueError("the draft returns new-row tiles only as slab outputs or in place (draft_slab_commit_shapes, "
                         "draft_ring_in_place_shapes)")
    if ring_in_place and (slab_outputs or not new_row_tiles):
        raise ValueError("the draft writes its ring in place only by new-row tiles and without slab outputs")
    if new_row_tiles and (block > SLAB_COMMIT_ROWS or c.window % SLAB_COMMIT_ROWS):
        raise ValueError(f"the draft writes a block's new rows in two {SLAB_COMMIT_ROWS}-row tiles")
    slab_height = SLAB_TILE_ROWS if slab_outputs and (requests, block) in _config().draft_slab_tile_shapes else 128
    if new_row_tiles and slab_height != 128:
        raise ValueError("the draft returns new-row tiles of whole slabs, not slab tiles (draft_slab_tile_shapes)")
    body, (R, rows, T, TT, dma_sems) = _make_body(c, block, eps, requests, slab_outputs, whole_projections,
                                                  eager_mlp_refills, double_fc, requests if commit_states else 0,
                                                  null_period, row_pair_wires, batched_head_dots, new_row_tiles,
                                                  ring_buffers, late_anchor_sends, double_embed_fetch, paired_visits,
                                                  field_rows, lent_projections, ring_in_place, split_reductions,
                                                  split_attention, slab_height, chip_gather,
                                                  lm_q_buffer, early_lm_chunks, lm_down_buffer, lm_chunk_pieces,
                                                  fc_anchor_sends, copies_before_barrier, one_hop_fc,
                                                  two_hop_reductions, late_slot0_bias, split_copies, fc_first,
                                                  mlp_slots, lm_ring, early_weights, mlp_lead, paired_mlp_dots,
                                                  grouped_lm_dots, projection_dots_first, scores_first,
                                                  fc_partial_in_stage, pair_lm, fp8, verify_row_runs,
                                                  lent_mlp_quarters=lent_mlp_quarters)
    fc_slots = (2,) if double_fc and not lent_projections else ()  # lent: the second piece in the down slots
    projection_columns = c.hidden if whole_projections else CHUNK
    RT, window, hidden = requests, c.window, c.hidden
    wire = (T // 2, CHUNK) if row_pair_wires else (T * CHUNK // 256, 128)  # one reduction partial's FP32 words
    n_aux = len(c.aux_layers)

    def local(weights, cache, positions, aux, logits, previous, position, forced_count, forced_anchor, *extra):
        weights = {name: weights[name][0] for name in WEIGHT_NAMES}
        cache = cache[0]
        if cache.dtype != ring_cache_dtype(fp8) or cache.shape[-2] != ring_cache_rows(c, fp8):
            raise ValueError(f"the DP2 draft (draft_ring_fp8={fp8}) got a {cache.dtype} ring of {cache.shape[-2]} rows")
        positions = positions[0].reshape(2, R, window)  # group-major: the group on an untiled axis
        commit, verify_lm = extra[:3 * commit_states], extra[3 * commit_states:]
        verify_lm = tuple(value[0] for value in verify_lm)
        if verify_rows is not None:  # the verify's final rows
            logits = logits[0].reshape(TT, hidden)
        else:
            logits = (logits[0] if row_logits else logits[0][:, :rows]).astype(jnp.float32).reshape(TT, SHARD_VOCAB)
        previous = previous[0].reshape(2, R, 128)
        aux = aux.reshape(n_aux, RT, ROWS, hidden)[:, :, :rows].reshape(n_aux, 2, T, hidden)
        scalars = jnp.stack((position, forced_count, forced_anchor)).reshape(3 * RT).astype(jnp.int32)
        commit_inputs, commit_scratch = (), ()
        if commit_states:  # the w2t buffer's VMEM stages the states (_StateCommit)
            bank, states, commit_rows = commit[0][0], commit[1][0], commit[2][0]
            scalars = jnp.concatenate((scalars, commit_rows.astype(jnp.int32)))
            commit_inputs = (bank, states)
            piece_bytes = _StateCommit.piece_bytes(bank)
            w2t_bytes = c.markov_rank * VOCAB * 2
            if bank.shape[1] % STATE_COMMIT_SPAN or w2t_bytes < piece_bytes:
                raise ValueError(f"the draft commits {STATE_COMMIT_SPAN}-layer state pieces in the w2t buffer")
            commit_scratch = (tpu.SemaphoreType.DMA((2, w2t_bytes // piece_bytes)),
                              tpu.SMEM((_StateCommit.counter_words(RT),), jnp.int32))
        query_rows = (8, 128) if batched_head_dots else (T, HEADS * c.head_dim)  # unused when batched
        fc_rows = (8, 128) if fc_partial_in_stage else (T, CHUNK)  # unused when fc_part is a view of stage
        packet_rows = (ARGMAX_FIELDS, 128) if field_rows else (T, 128)
        o_slots, down_slots = _lent_slot_counts() if lent_projections else (1, 1)
        if lent_projections and (LENT_W2T_DOWN * 2 * MLP_PADDED + HEADS * c.head_dim) * CHUNK > c.markov_rank * VOCAB:
            raise ValueError("the draft's w2t buffer is too small for its lent o/down chunks")
        if lent_projections and 2 * MLP_PADDED + 2 * HEADS * c.head_dim > FC_PIECE:
            raise ValueError("the draft's fc buffer is too small for its lent o/down chunks")
        if lent_projections and (LENT_LOGITS_O * HEADS * c.head_dim * CHUNK * 2
                                 + double_fc * T * FC_PIECE * 2 > TT * SHARD_VOCAB * 4):
            raise ValueError("the draft's logits buffer is too small for its lent o chunks and fc aux columns")
        if lent_projections and double_fc and _lent_slot_counts()[1] * 2 * MLP_PADDED < FC_PIECE:
            raise ValueError("the draft's down slots are too small for its second fc piece")
        if lm_down_buffer and down_slots * 2 * MLP_PADDED * CHUNK != c.hidden * LM_CHUNK:
            raise ValueError("the draft views its down slots as one LM head chunk: they must hold its bytes exactly")
        bf16 = jnp.dtype(jnp.bfloat16)
        a_bytes = max(pool_alias.storage_size((*fc_slots, FC_PIECE, CHUNK), bf16),
                      2 * (mlp_slots - 1) * pool_alias.storage_size((hidden, MLP_QUARTER), bf16))
        smalls = [tpu.VMEM((R, window), jnp.int32), tpu.VMEM((R, 128), jnp.int32)]
        smalls += [tpu.VMEM(*_small_shape(c, name)) for name in VMEM_NAMES]
        scratch = (
            *smalls,
            tpu.VMEM((*fc_slots, T, FC_PIECE), jnp.bfloat16),  # aux_ref: the group's aux columns of one (two) fc pieces
            # a_buf: one (two) fc pieces, then the chunk spare; raw with mlp_slots, then the other MLP quarter slots
            tpu.VMEM((a_bytes // 128, 128), jnp.uint8) if mlp_slots > 1
            else tpu.VMEM((*fc_slots, FC_PIECE, CHUNK), jnp.bfloat16),
            tpu.VMEM((hidden, HEADS * c.head_dim), jnp.bfloat16),  # q_buf
            tpu.VMEM((hidden, 2 * c.head_dim), jnp.bfloat16),  # kv_buf
            tpu.VMEM((o_slots * HEADS * c.head_dim, projection_columns), jnp.bfloat16),  # o_buf
            tpu.VMEM((hidden, MLP_QUARTER), jnp.bfloat16),  # gate_buf (an MLP quarter, or an LM chunk)
            tpu.VMEM((hidden, MLP_QUARTER), jnp.bfloat16),  # up_buf
            tpu.VMEM((down_slots * 2 * MLP_PADDED, projection_columns), jnp.bfloat16),  # down_buf
            # w2t_buf (raw with commit_states or lent_projections)
            tpu.VMEM((c.markov_rank * VOCAB * 2 // 128, 128), jnp.uint8) if commit_states or lent_projections
            else tpu.VMEM((c.markov_rank, VOCAB), jnp.bfloat16),
            tpu.VMEM((2, R, 16, c.markov_rank), jnp.bfloat16),  # w1_blk
            tpu.VMEM((2, 16, hidden) if double_embed_fetch else (16, hidden), jnp.bfloat16),  # embed_blk
            tpu.VMEM((R, ROW_PACKED, 128), jnp.float32),  # bcast_buf
            tpu.VMEM((2, R, 16, 2 * c.head_dim), jnp.float32),  # rope_blk
            tpu.VMEM((ring_buffers, ring_cache_rows(c, fp8), 2 * c.head_dim), ring_cache_dtype(fp8)),  # ring_vmem
            # logits_vmem: verify logits, then LM logits (rows half T + r); raw with lent_projections
            tpu.VMEM((TT * SHARD_VOCAB * 4 // 128, 128), jnp.uint8) if lent_projections
            else tpu.VMEM((TT, SHARD_VOCAB), jnp.float32),
            tpu.VMEM(fc_rows, jnp.float32),  # fc_part
            tpu.VMEM((R, 128), jnp.int32),  # tokens_v
            # stage, local_recv: one slot (a reduction's gather needs every peer past the previous one); with
            # two_hop_reductions local_recv holds both hosts' partials in a slot each for o and down
            tpu.VMEM((1, 8, *wire), jnp.float32),  # stage
            tpu.VMEM((2, 16, *wire) if two_hop_reductions else (1, 8, *wire), jnp.float32),  # local_recv
            tpu.VMEM((1, 2, *wire), jnp.float32),  # host_packed
            tpu.VMEM((1, 16 if one_hop_fc else 8, *wire), jnp.float32),  # gather_recv
            tpu.VMEM((2, GROUP, R, 128), jnp.int32),  # tiny_recv
            tpu.VMEM((2, *packet_rows), jnp.int32),  # argmax_send (group-major)
            tpu.VMEM((RANKS, *packet_rows), jnp.int32),  # argmax_recv
            tpu.VMEM((T, 2 * c.head_dim), jnp.float32),  # newkv_buf (FP32, BF16 values: aligned pair reads)
            tpu.VMEM((T, hidden), jnp.bfloat16),  # x_ref: the block rows' hidden state
            tpu.VMEM((T, hidden), jnp.bfloat16),  # ctx_ref: the normed context features
            tpu.VMEM((2 * T if pair_lm else T, hidden), jnp.bfloat16),  # h_ref: normed rows (with pair_lm the twin's)
            tpu.VMEM(query_rows, jnp.float32),  # q_ref (FP32: 8-row aligned pair reads)
            tpu.VMEM((R, 16, 2 * c.head_dim), jnp.bfloat16),  # blk_ref: each request's block K/V rows (padded)
            tpu.VMEM(query_rows, jnp.float32),  # att_ref: attention outputs
            tpu.VMEM((-(-R // 8) * 8, window), jnp.int32),  # allowed_ref: context mask (whole 8-row blocks)
            # slab_buf: new-row slabs (with new_row_tiles their tiles) on their way out
            # (FP8: uint8 tiles, then the two scale tiles)
            tpu.VMEM((ring_buffers, 4, RING_FP8_TILE_ROWS, 2 * c.head_dim), jnp.uint8) if fp8 else
            tpu.VMEM((ring_buffers, 2, SLAB_COMMIT_ROWS if new_row_tiles else slab_height, 2 * c.head_dim), jnp.bfloat16),
            tpu.SemaphoreType.DMA((dma_sems,)),
            tpu.SemaphoreType.DMA((len(SMALL_NAMES),)),
            tpu.SemaphoreType.DMA((2 * SEMS_PER_SLOT,)),
            tpu.SemaphoreType.DMA((2 * SEMS_PER_SLOT,)),
            *commit_scratch,
            # the selected head queries and the unplaced head outputs (batched_head_dots)
            *(tpu.VMEM((HEADS, T, 2 * c.head_dim), jnp.float32),) * (2 * batched_head_dots),
            # pair_send: the twin's rows' logits of this group's vocabulary half, a dot group a slot (pair_lm)
            *(tpu.VMEM((PAIR_LM_SEND_SLOTS, T, lm_dot_group * LM_CHUNK), jnp.float32),) * pair_lm,
        )
        cache_index = 1 + 4 + len(verify_lm) + len(WEIGHT_NAMES)
        slabs_shape = (R, c.layers, 2, slab_height, 2 * c.head_dim)
        cache_outputs = () if ring_in_place else (
            jax.ShapeDtypeStruct(slabs_shape if slab_outputs else cache.shape, cache.dtype),)
        tokens, positions_out, *cache_out = pl.pallas_call(
            body,
            name="dspark_dp2_fused_draft",
            out_shape=(
                jax.ShapeDtypeStruct((2, R, 128), jnp.int32),
                jax.ShapeDtypeStruct((2, R, window), jnp.int32),
                *cache_outputs,
            ),
            grid_spec=tpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[pl.BlockSpec(memory_space=tpu.HBM)
                          for _ in range(4 + len(verify_lm) + len(WEIGHT_NAMES) + 1 + len(commit_inputs))],
                out_specs=[pl.BlockSpec(memory_space=tpu.HBM) for _ in range(2 + len(cache_outputs))],
                scratch_shapes=scratch,
            ),
            input_output_aliases={} if slab_outputs or ring_in_place else {cache_index: 2},
            compiler_params=tpu.CompilerParams(collective_id=25, vmem_limit_bytes=64 * 1024**2,
                                               disable_bounds_checks=unchecked,
                                               disable_semaphore_checks=semaphore_unchecked),
        )(scalars, aux, positions, logits, previous, *verify_lm, *[weights[name] for name in WEIGHT_NAMES], cache,
          *commit_inputs)
        # With ring_in_place the kernel wrote the ring in place, as the bank below.
        cache_out = cache if ring_in_place else cache_out[0]
        if slab_outputs:
            cache_out = _commit_slabs(scalars, cache_out, cache, block)
        # The kernel wrote the bank in place (as the decoder's in-place KDA writes): it is returned as it came in.
        banks = (commit[0],) if commit_states else ()
        return tokens.reshape(RT, 128), cache_out[None], positions_out.reshape(1, RT, window), *banks

    program = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P(), P("tp"), P(), P(), P(), P())
            + (P("tp"),) * (3 * commit_states + (verify_rows is not None)),
            out_specs=(P(), P("tp"), P()) + (P("tp"),) * commit_states,
            check_vma=False,
        ),
        donate_argnums=(1, 9) if commit_states else (1,),
    )

    def fused_draft(weights, cache, positions, aux, logits, previous, position, forced_count, forced_anchor=None,
                    commit=(), verify_lm_head=None):
        if forced_anchor is None:
            forced_anchor = jnp.full_like(position, -1)
        if (verify_lm_head is None) != (verify_rows is None):
            raise ValueError("the draft takes the target's LM head exactly when it projects the verify rows")
        return program(weights, cache, positions, aux, logits, previous, position, forced_count, forced_anchor,
                       *commit, *(() if verify_lm_head is None else (verify_lm_head,)))

    return fused_draft
