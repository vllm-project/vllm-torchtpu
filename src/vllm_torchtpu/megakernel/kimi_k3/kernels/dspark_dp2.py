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

from vllm_torchtpu.megakernel.common import collectives32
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
    _rms_norm,
    _rope,
    _rope_rows,
    _rotation,
    _select_rows,
    pack,
    unpack,
)

GROUP = 16  # ranks per data group
HEADS = 6  # query heads per rank (one KV head)
SHARD_VOCAB = 5120  # TP32 vocabulary rows per shard
VOCAB = 2 * SHARD_VOCAB  # vocabulary rows per rank: TP32 shards i and i + 16
LM_CHUNK = 256  # LM head columns per chunk (the MLP quarter buffers)
LM_CHUNKS = VOCAB // LM_CHUNK  # 40
FC_PIECE = 1792  # fc rows staged at a time: 5 per TP32 quarter, each inside one aux layer (7168 = 4 pieces)
MLP_QUARTER = MLP_PADDED // 2  # 256 MLP channels per step (two per 512-padded TP32 half)

VMEM_NAMES = (
    "ln1", "ln2", "qnorm", "kvnorm", "hidden_norm", "final_norm", "mask_embed",
    "rot_q", "rot_kv", "head_ones", "kv_ones", "head_select", "head_place",
)
HBM_NAMES = ("q", "kv", "o", "gate", "up", "down", "fc", "lm_head", "w2t", "w1", "embed", "rope")
WEIGHT_NAMES = VMEM_NAMES + HBM_NAMES
SMALL_NAMES = ("positions", "previous") + VMEM_NAMES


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


def _make_body(c: DraftConfig, block: int, eps: float, total: int, slab_outputs: bool = False):
    """``slab_outputs``: the third output is the group's new-row slabs ``[R, layers, 2, 128, 2 head_dim]``
    (:func:`_commit_slabs` writes them), not the ring cache."""
    layers, window, hidden = c.layers, c.window, c.hidden
    RT = total
    R = total // 2  # requests per group
    rows = 4 if block <= 4 else ROWS
    T = R * rows  # the group's rows
    TT = RT * rows
    kv_width = 2 * c.head_dim
    q_width = HEADS * c.head_dim  # 384
    scale = c.head_dim ** -0.5

    # DMA semaphores: 0 logits, 1 fc, 2..7 layer weights, 8 w2t, 9 own RS chunk, 10 aux,
    # 11 + j embed, 11 + R + j / 11 + 2R + j RoPE (anchor / new), 11 + 4R/5R + j w1, 11 + 6R .. +3 ring.
    SEM_FC, SEM_W2T, SEM_OWN = 1, 8, 9
    SEM_EMBED = 11
    SEM_RING = 11 + 6 * R
    DMA_SEMS = SEM_RING + 4
    SEM_TWIN = SEMS_PER_SLOT + SEM_BCAST  # remote semaphores 160, 161 (slot 1's unused broadcast range)

    def body(scalars, *refs):
        aux_hbm, positions_hbm, logits_hbm, previous_hbm = refs[:4]
        refs = refs[4:]
        weights = dict(zip(WEIGHT_NAMES, refs[: len(WEIGHT_NAMES)], strict=True))
        cache_in = refs[len(WEIGHT_NAMES)]
        tokens_out, positions_out, cache_out = refs[len(WEIGHT_NAMES) + 1: len(WEIGHT_NAMES) + 4]
        scratch = refs[len(WEIGHT_NAMES) + 4:]
        small = dict(zip(SMALL_NAMES, scratch[: len(SMALL_NAMES)], strict=True))
        (
            aux_ref, a_buf, q_buf, kv_buf, o_buf, gate_buf, up_buf, down_buf, w2t_buf, w1_blk, embed_blk, bcast_buf,
            rope_blk, ring_vmem, logits_vmem, fc_part, tokens_v, stage, local_recv, host_packed, gather_recv,
            tiny_recv, argmax_send, argmax_recv, newkv_buf, x_ref, ctx_ref, h_ref, q_ref, blk_ref, att_ref, allowed_ref,
            slab_buf, dma_sems, small_sems, sends, recvs,
        ) = scratch[len(SMALL_NAMES):]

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
            for item in copies:
                item.wait()

        # ---------------- group collectives ----------------
        def host_reduce_gather(chunk32, slot, dest, residual):
            """FP32 [T, 896] chunk partial of this host lane -> the group's [T, 7168] sum (BF16-rounded), into
            ``dest`` (added to it with ``residual``) one 896-column chunk at a time: no full-row FP32 value."""
            with _phase("ar_host"):
                host_packed[slot, local_host] = pack(_bf16(chunk32))
                exchange(lambda o: host_packed.at[slot, local_host], lambda o: host_packed.at[slot, local_host], (8,),
                         SEM_HOST, slot)
                reduced = unpack(host_packed[slot, 0], T, CHUNK) + unpack(host_packed[slot, 1], T, CHUNK)
            with _phase("ar_gather"):
                gather_recv[slot, lane] = pack(_bf16(reduced))
                exchange(lambda o: gather_recv.at[slot, lane], lambda o: gather_recv.at[slot, lane], range(1, 8),
                         SEM_GATHER, slot)
                for j in range(8):
                    columns = pl.ds(j * CHUNK, CHUNK)
                    part = unpack(gather_recv[slot, j], T, CHUNK)
                    dest[:, columns] = _bf16(_f32(dest[:, columns]) + part if residual else part)

        def norm_rows(src, weight, dst):
            """``_rms_norm`` of ``src``'s rows into ``dst`` in 32-row blocks."""
            step = math.gcd(T, 32)
            for start in range(0, T, step):
                dst[pl.ds(start, step)] = _rms_norm(src[pl.ds(start, step)], weight, eps)

        def all_reduce_start(lhs_bf16, weight_ref, slot, refill, refill_sem):
            """Project through a chunk-permuted ``[K, 7168]`` weight streamed one 896-column chunk at a time
            (double-buffered with a view of ``a_buf``); chunk k goes to peer ``rank ^ k`` after its matmul."""
            copies, own = [], None
            spare = a_buf.at[pl.ds(0, weight_ref.shape[0]), pl.ds(0, CHUNK)]
            pending_refill = None
            for k in range(8):
                current = weight_ref if k % 2 == 0 else spare
                if pending_refill is not None:
                    pending_refill.wait()
                if k < 7:
                    destination = spare if k % 2 == 0 else weight_ref
                    pending_refill = copy(refill.at[:, pl.ds((k + 1) * CHUNK, CHUNK)], destination, refill_sem)
                    pending_refill.start()
                partial = _dot(lhs_bf16, current[...])  # [T, 896] FP32
                stage[slot, k] = pack(_bf16(partial))
                if k == 0:
                    own = copy(stage.at[slot, 0], local_recv.at[slot, lane], SEM_OWN)
                    own.start()
                else:
                    item = remote(stage.at[slot, k], local_recv.at[slot, lane], slot * SEMS_PER_SLOT + SEM_RS + k,
                                  rank ^ k)
                    item.start()
                    copies.append(item)
            return own, copies

        def all_reduce_finish(handles, slot, dest):
            own, copies = handles
            with _phase("ar_rs"):
                for item in copies:
                    item.wait()
                own.wait()
                chunk = sum(unpack(local_recv[slot, k], T, CHUNK) for k in range(8))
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
        # buffer takes the slice two visits on at once.
        def ring_in(request, layer, b):
            return copy(cache_in.at[first + request, layer], ring_vmem.at[b], SEM_RING + b)

        def slab_out(b, i, request=0, layer=0, start=0):
            target = (cache_out.at[request, layer, i] if slab_outputs
                      else cache_out.at[first + request, layer, pl.ds(start, 128)])
            return copy(slab_buf.at[b, i], target, SEM_RING + 2 + b)

        # ---------------- prologue ----------------
        phase("g_prologue")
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
        logits_copy = copy(logits_hbm, logits_vmem, 0)  # every request's verify logits (this rank's TP32 shard)
        logits_copy.start()
        ring_in(0, 0, 0).start()
        if R > 1:
            ring_in(1, 0, 1).start()

        # ---------------- verify argmax (all 32 ranks), acceptance, anchor ----------------
        phase("g_accept")
        for item in small_copies:
            item.wait()
        logits_copy.wait()
        # Every request's local argmax / runner-up over this rank's shard, 32 rows at a time.
        step = math.gcd(T, 32)  # blocks within one group's rows
        vocab_iota = jax.lax.broadcasted_iota(jnp.int32, (step, SHARD_VOCAB), 1)
        out_lane = jax.lax.broadcasted_iota(jnp.int32, (step, 128), 1)
        for start in range(0, TT, step):
            verify_logits = logits_vmem[pl.ds(start, step)]  # [step, 5120] FP32
            local_best = jnp.max(verify_logits, axis=1, keepdims=True)
            local_id = jnp.min(jnp.where(verify_logits == local_best, vocab_iota, SHARD_VOCAB), axis=1, keepdims=True)
            local_second = jnp.max(jnp.where(vocab_iota == local_id, NEG, verify_logits), axis=1, keepdims=True)
            argmax_send[start // T, pl.ds(start % T, step)] = jnp.where(
                out_lane == 0, jax.lax.bitcast_convert_type(local_best, jnp.int32),
                jnp.where(out_lane == 1, local_id + rank * SHARD_VOCAB,
                          jnp.where(out_lane == 2, jax.lax.bitcast_convert_type(local_second, jnp.int32), 0)),
            )
        # Each rank sends every peer the rows of the peer's group: offsets < 16 stay in the group.
        argmax_recv[rank] = argmax_send[group]
        accept_copies = [
            remote(argmax_send.at[group if offset < GROUP else 1 - group], argmax_recv.at[rank],
                   SEMS_PER_SLOT + SEM_TINY + offset, rank ^ offset)
            for offset in range(1, RANKS)
        ]
        for item in accept_copies:
            item.start()
        for item in accept_copies:
            item.wait()
        # Running reduction over the 32 source ranks in rank order ([T, 1] state; a [32, R, rows, 1] value pads
        # every row group to a whole tile): the lowest rank wins ties, the runner-up is the larger of every rank's
        # second and the best of the ranks that did not win.
        best = second_best = seconds_max = None
        target_ids = None
        for source in range(RANKS):
            packet_r = argmax_recv[source]  # [T, 128] int32
            value = jax.lax.bitcast_convert_type(packet_r[:, 0:1], jnp.float32)
            second = jax.lax.bitcast_convert_type(packet_r[:, 2:3], jnp.float32)
            ident = packet_r[:, 1:2]
            if source == 0:
                best, target_ids, second_best, seconds_max = value, ident, jnp.full_like(value, NEG), second
                continue
            better = value > best
            second_best = jnp.where(better, best, jnp.maximum(second_best, value))
            target_ids = jnp.where(better, ident, target_ids)
            best = jnp.maximum(best, value)
            seconds_max = jnp.maximum(seconds_max, second)
        runner_up = jnp.maximum(seconds_max, second_best).reshape(R, rows, 1)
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
        layer_buffers = {"q": q_buf, "kv": kv_buf, "o": o_buf, "gate": gate_buf, "up": up_buf, "down": down_buf}
        layer_sems = {"q": 2, "kv": 3, "o": 4, "gate": 5, "up": 6, "down": 7}

        def layer_copy(name, layer, half=0):
            if name in ("down", "o"):  # the first 896-column chunk; the rest streams in all_reduce_start
                return copy(weights[name].at[layer, :, pl.ds(0, CHUNK)], layer_buffers[name], layer_sems[name])
            if name in ("gate", "up"):  # one 256-channel quarter
                return copy(weights[name].at[layer, :, pl.ds(half * MLP_QUARTER, MLP_QUARTER)], layer_buffers[name],
                            layer_sems[name])
            return copy(weights[name].at[layer], layer_buffers[name], layer_sems[name])

        # Anchor embeddings, from inside the group: token t's TP32 shard s = t // 5120 is held by group rank s % 16
        # (local rows (s // 16) * 5120 + t % 5120), which sends the row to the 15 group peers.
        shard = anchor_token // SHARD_VOCAB
        owner = shard % GROUP  # group rank
        owner_row = (shard // GROUP) * SHARD_VOCAB + anchor_token % SHARD_VOCAB

        for j in range(R):
            @pl.when(grank == owner[j])
            def send_anchor_row(j=j):
                embed_start = pl.multiple_of((owner_row[j] // 16) * 16, 16)
                item = copy(weights["embed"].at[pl.ds(embed_start, 16)], embed_blk, SEM_EMBED + j)
                item.start()
                item.wait()
                row = _select_rows(_f32(embed_blk[...]), owner_row[j] % 16, 1)
                bcast_buf[j] = pack(_bf16(row))
                copies = [remote(bcast_buf.at[j], bcast_buf.at[j], SEM_BCAST + j, rank ^ offset)
                          for offset in range(1, GROUP)]
                for item in copies:
                    item.start()
                for item in copies:
                    item.wait_send()

        def receive_anchor_rows():
            for j in range(R):
                @pl.when(grank != owner[j])
                def receive_anchor_row(j=j):
                    remote(bcast_buf.at[j], bcast_buf.at[j], SEM_BCAST + j, rank).wait_recv()

        def w1_drain(slot):
            return [item for item in w1_copies[slot] if item is not None]

        # ---------------- fc ----------------
        phase("g_fc")
        pending = {name: layer_copy(name, 0) for name in layer_buffers}
        for name in ("kv", "q", "o", "gate", "up", "down"):
            pending[name].start()
        w2t_copy = copy(weights["w2t"], w2t_buf, SEM_W2T)
        w2t_copy.start()

        pieces = FC_IN // FC_PIECE
        for k in range(2):  # TP32 quarter 2 lh + k of the 35840 context features
            for piece in range(pieces):
                item = copy(weights["fc"].at[k, pl.ds(piece * FC_PIECE, FC_PIECE)], a_buf, SEM_FC)
                item.start()
                for lh in range(2):
                    @pl.when(local_host == lh)
                    def fc_branch(lh=lh, k=k, piece=piece, item=item):
                        start = (2 * lh + k) * FC_IN + piece * FC_PIECE
                        layer_index, lo = start // hidden, start % hidden  # one aux layer per piece
                        aux_item = tpu.make_async_copy(
                            aux_hbm.at[layer_index, group, :, pl.ds(lo, FC_PIECE)], aux_ref,
                            small_sems.at[0])
                        aux_item.start()
                        aux_item.wait()
                        item.wait()
                        total = _dot(aux_ref[...], a_buf[...])  # [T, 896]
                        if k == 0 and piece == 0:
                            fc_part[...] = total
                        else:
                            fc_part[...] = fc_part[...] + total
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

        def visit(j, b, layer, jp, q_rows, new_rows):
            """Request ``j`` (traced) of ``layer`` on ring buffer ``b``: new rows in, attention, slabs out, the
            slice two visits on in."""
            ring_in(j, layer, b).wait()

            def wait_slabs():
                for i in range(2):
                    slab_out(b, i).wait()

            if layer > 0 or (isinstance(jp, int) and jp > 0):
                wait_slabs()
            elif not isinstance(jp, int):
                pl.when(jp > 0)(wait_slabs)
            base = scalars[first + j]  # the verify step's first position
            slots = [(base + k) % window for k in range(block)]
            for i, slab_start in enumerate((slots[0] // 128 * 128, slots[block - 1] // 128 * 128)):
                slab_start = pl.multiple_of(slab_start, 128)
                slab_ref = ring_vmem.at[b, pl.ds(slab_start, 128)]
                slab = slab_ref[...]
                slab_rows = jax.lax.broadcasted_iota(jnp.int32, slab.shape, 0) + slab_start
                for k in range(block):
                    slab = jnp.where(slab_rows == slots[k], _bf16(new_rows[k:k + 1]), slab)
                slab_ref[...] = slab
                slab_buf[b, i] = slab
            ring_tile = ring_vmem[b]
            heads_q = jnp.concatenate(
                [_bf16(_dot(_bf16(q_rows), small["head_select"][head])) for head in range(HEADS)], axis=0)  # [6 rows, 128]
            block_tile = blk_ref[j]
            mask_rows = allowed_ref[pl.ds(pl.multiple_of(j // 8 * 8, 8), 8)]  # the aligned 8 rows holding row j
            mask_row = jnp.sum(jnp.where(jax.lax.broadcasted_iota(jnp.int32, mask_rows.shape, 0) == j % 8, mask_rows, 0),
                               axis=0, keepdims=True)
            s_ctx = _attention_scores(heads_q, ring_tile) * scale
            s_blk = _attention_scores(heads_q, block_tile) * scale
            s_ctx = jnp.where(mask_row != 0, s_ctx, NEG)
            s_blk = jnp.where(block_allowed6, s_blk, NEG)
            maximum = jnp.maximum(jnp.max(s_ctx, axis=1, keepdims=True), jnp.max(s_blk, axis=1, keepdims=True))
            p_ctx = jnp.exp(s_ctx - maximum)
            p_blk = jnp.exp(s_blk - maximum)
            denominator = jnp.sum(p_ctx, axis=1, keepdims=True) + jnp.sum(p_blk, axis=1, keepdims=True)
            inverse = 1.0 / denominator
            out = _dot(_bf16(p_ctx * inverse), ring_tile) + _dot(_bf16(p_blk * inverse), block_tile)
            attended_j = jnp.zeros((rows, q_width), jnp.float32)
            for head in range(HEADS):
                attended_j = attended_j + _dot(_bf16(out[head * rows:(head + 1) * rows]), small["head_place"][head])
            for i, slab_start in enumerate((slots[0] // 128 * 128, slots[block - 1] // 128 * 128)):
                slab_out(b, i, j, layer, pl.multiple_of(slab_start, 128)).start()
            if layer + 1 < layers:
                # The buffer's next visit: two requests on, else the next layer's first request of this parity.
                wrap = j + 2 >= R
                ring_in(jnp.where(wrap, j % 2, j + 2), layer + jnp.where(wrap, 1, 0), b).start()
            else:
                @pl.when(j + 2 < R)
                def _():
                    ring_in(j + 2, layer, b).start()
            return attended_j

        slot0_bias = [None]

        def w1_rows_for(tokens, slot):
            return jnp.concatenate(
                [_bf16(_select_rows(_f32(w1_blk[slot, j]), tokens[j] % 16, 1)) for j in range(R)], axis=0
            )

        def compute_slot0_bias():
            for item in w1_drain(0):
                item.wait()
            w2t_copy.wait()
            slot0_bias[0] = _dot(w1_rows_for(anchor_token, 0), w2t_buf[...])  # [R, 10240]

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
            if layer + 1 < layers:
                pending["q"] = layer_copy("q", layer + 1)
                pending["q"].start()
            sumsq = _grouped_sumsq(_f32(q), small["head_ones"][...])
            normed = _f32(q) * jax.lax.rsqrt(sumsq * (1.0 / c.head_dim) + eps)
            q = _bf16(_f32(_bf16(normed)) * _f32(small["qnorm"][layer]))
            q = _rope(q, small["rot_q"][...], cos_q, sin_q)

            phase("g_attend")
            q_ref[...] = _f32(q)
            blk_ref[...] = jnp.pad(block_kv.reshape(R, rows, kv_width), ((0, 0), (0, 16 - rows), (0, 0)))

            def pair(jp, carry, layer=layer):
                start = pl.multiple_of(jp * 2 * rows, 2 * rows)  # 8-row aligned: the pair's rows in the FP32 refs
                q8, new8 = q_ref[pl.ds(start, 2 * rows)], newkv_buf[pl.ds(start, 2 * rows)]
                first_rows = visit(2 * jp, 0, layer, jp, q8[:rows], new8[:rows])
                second_rows = visit(2 * jp + 1, 1, layer, jp, q8[rows:], new8[rows:])
                att_ref[pl.ds(start, 2 * rows)] = jnp.concatenate((first_rows, second_rows), axis=0)
                return carry

            if R // 2:
                jax.lax.fori_loop(0, R // 2, pair, 0)
            if R % 2:  # the last request alone, on buffer 0 (its rows start 8-row aligned)
                start = (R - 1) * rows
                att_ref[pl.ds(start, rows)] = visit(R - 1, 0, layer, R // 2, q_ref[pl.ds(start, rows)],
                                                    newkv_buf[pl.ds(start, rows)])
            attended = _bf16(att_ref[...])

            phase("g_o")
            pending["o"].wait()
            handles = all_reduce_start(attended, o_buf, 0, weights["o"].at[layer], layer_sems["o"])
            if layer + 1 < layers:
                pending["o"] = layer_copy("o", layer + 1)
                pending["o"].start()
            if layer == 0:
                compute_slot0_bias()
            all_reduce_finish(handles, 0, x_ref)

            phase("g_mlp")
            norm_rows(x_ref, small["ln2"][layer], h_ref)
            activations = []
            for half in range(4):
                pending["gate"].wait()
                gate = _bf16(_dot(h_ref[...], gate_buf[...]))  # [T, 256] (zero padding channels)
                pending["up"].wait()
                up = _bf16(_dot(h_ref[...], up_buf[...]))
                if half < 3 or layer + 1 < layers:
                    nxt_layer, nxt_half = (layer, half + 1) if half < 3 else (layer + 1, 0)
                    pending["gate"] = layer_copy("gate", nxt_layer, nxt_half)
                    pending["gate"].start()
                    pending["up"] = layer_copy("up", nxt_layer, nxt_half)
                    pending["up"].start()
                gate32 = _f32(gate)
                activations.append(_bf16(_f32(_bf16(gate32 * jax.nn.sigmoid(gate32))) * _f32(up)))
            activation = jnp.concatenate(activations, axis=1)  # [T, 1024]
            phase("g_down")
            pending["down"].wait()
            handles = all_reduce_start(activation, down_buf, 0, weights["down"].at[layer], layer_sems["down"])
            if layer + 1 < layers:
                pending["down"] = layer_copy("down", layer + 1)
                pending["down"].start()
                pending["kv"].wait()
                pending["kv"] = None
                newkv_buf[...] = _f32(kv_rows(ctx_ref[...], layer + 1, cos_new, sin_new))
            all_reduce_finish(handles, 0, x_ref)

        # ---------------- LM head (10240 vocabulary rows: TP32 shards i, i + 16) ----------------
        phase("g_lm")
        norm_rows(x_ref, small["final_norm"][...], h_ref)
        chunk_buffers = (gate_buf, up_buf)
        chunk_sems = (5, 6)

        def chunk_copy(chunk):
            return copy(weights["lm_head"].at[:, pl.ds(chunk * LM_CHUNK, LM_CHUNK)], chunk_buffers[chunk % 2],
                        chunk_sems[chunk % 2])

        chunk_copies = [chunk_copy(chunk) for chunk in range(2)]
        for item in chunk_copies:
            item.start()
        per_half = SHARD_VOCAB // LM_CHUNK
        for chunk in range(LM_CHUNKS):
            chunk_copies[chunk % 2].wait()
            logits = _f32(_bf16(_dot(h_ref[...], chunk_buffers[chunk % 2][...])))
            if chunk + 2 < LM_CHUNKS:
                chunk_copies[chunk % 2] = chunk_copy(chunk + 2)
                chunk_copies[chunk % 2].start()
            half, column = chunk // per_half, (chunk % per_half) * LM_CHUNK
            logits_vmem[pl.ds(half * T, T), pl.ds(column, LM_CHUNK)] = logits

        # ---------------- Markov sampling (greedy) ----------------
        phase("g_markov")
        tokens = tokens_v[...]
        token_lane = jax.lax.broadcasted_iota(jnp.int32, (R, 128), 1)
        vocab_lane = jax.lax.broadcasted_iota(jnp.int32, (1, VOCAB), 1)
        # Local row l is TP32 shard grank + 16 (l // 5120): global ids increase with l.
        global_of = (grank + GROUP * (vocab_lane // SHARD_VOCAB)) * SHARD_VOCAB + vocab_lane % SHARD_VOCAB
        previous = anchor_token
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
        for b in range(min(R, 2)):
            for i in range(2):
                slab_out(b, i).wait()
        tokens_copy.wait()
        positions_copy.wait()
        tokens_twin.wait()
        positions_twin.wait()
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
    """(inside the draft's shard_map) This rank's group's new-row slabs ``slabs [R, layers, 2, 128, 128]`` (as the
    kernel's ``slab_outputs``) into ``cache [RT, layers, window, 128]`` in place, where the kernel's slab writes land:
    request ``j``'s two slabs hold its first and last new rows (one slab twice when they share it)."""
    R, layers = slabs.shape[:2]
    window = cache.shape[2]

    def body(scalars_ref, slabs_ref, cache_in, cache_out, semaphore):
        first = jax.lax.axis_index("tp") // GROUP * R

        def slab_copy(j, layer, i):
            slot = (scalars_ref[first + j] + (block - 1) * i) % window
            return tpu.make_async_copy(slabs_ref.at[j, layer, i],
                                       cache_out.at[first + j, layer, pl.ds(pl.multiple_of(slot // 128 * 128, 128), 128)],
                                       semaphore.at[0])

        @pl.loop(0, R)
        def issue(j):
            for layer in range(layers):
                for i in range(2):
                    slab_copy(j, layer, i).start()

        @pl.loop(0, R)
        def retire(j):
            for layer in range(layers):
                for i in range(2):
                    slab_copy(j, layer, i).wait()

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


def make_fused_draft_dp2(c: DraftConfig, mesh, block: int, *, requests: int, eps: float | None = None):
    """As :func:`dspark.make_fused_draft` (greedy) for ``requests`` over both data groups: ``(weights, cache
    [32, RT, layers, window, 128], positions [1, RT, window], aux, logits [32, RT, 8, 5120], previous [1, RT,
    128], position, forced_count, forced_anchor) -> (vectors [RT, 128], cache, positions [1, RT, window])``."""
    from jax.sharding import PartitionSpec as P

    if mesh.size != RANKS:
        raise ValueError("the DP2 draft needs the 32-rank mesh")
    if requests % 2 or not 2 <= block <= ROWS or (block > 4 and requests > 16):
        raise ValueError("the DP2 draft takes an even request count, a block of 2..8 (above 4: up to 16 requests)")
    eps = c.eps if eps is None else eps
    # A kernel that communicates has its outputs copied out and an aliased operand copied in (the ring cache, every
    # request's window); at these shapes it returns only the new-row slabs and a local kernel writes them.
    slab_outputs = (requests, block) in _config().draft_slab_commit_shapes
    body, (R, rows, T, TT, dma_sems) = _make_body(c, block, eps, requests, slab_outputs)
    RT, window, hidden = requests, c.window, c.hidden
    packed = T * CHUNK // 256
    n_aux = len(c.aux_layers)

    def local(weights, cache, positions, aux, logits, previous, position, forced_count, forced_anchor):
        weights = {name: weights[name][0] for name in WEIGHT_NAMES}
        cache = cache[0]
        positions = positions[0].reshape(2, R, window)  # group-major: the group on an untiled axis
        logits = logits[0][:, :rows].astype(jnp.float32).reshape(TT, SHARD_VOCAB)
        previous = previous[0].reshape(2, R, 128)
        aux = aux.reshape(n_aux, RT, ROWS, hidden)[:, :, :rows].reshape(n_aux, 2, T, hidden)
        scalars = jnp.stack((position, forced_count, forced_anchor)).reshape(3 * RT).astype(jnp.int32)
        smalls = [tpu.VMEM((R, window), jnp.int32), tpu.VMEM((R, 128), jnp.int32)]
        smalls += [tpu.VMEM(*_small_shape(c, name)) for name in VMEM_NAMES]
        scratch = (
            *smalls,
            tpu.VMEM((T, FC_PIECE), jnp.bfloat16),  # aux_ref: the group's aux columns of one fc piece
            tpu.VMEM((FC_PIECE, CHUNK), jnp.bfloat16),  # a_buf: fc pieces, then the streamed o/down chunk spare
            tpu.VMEM((hidden, HEADS * c.head_dim), jnp.bfloat16),  # q_buf
            tpu.VMEM((hidden, 2 * c.head_dim), jnp.bfloat16),  # kv_buf
            tpu.VMEM((HEADS * c.head_dim, CHUNK), jnp.bfloat16),  # o_buf
            tpu.VMEM((hidden, MLP_QUARTER), jnp.bfloat16),  # gate_buf (an MLP quarter, or an LM chunk)
            tpu.VMEM((hidden, MLP_QUARTER), jnp.bfloat16),  # up_buf
            tpu.VMEM((2 * MLP_PADDED, CHUNK), jnp.bfloat16),  # down_buf
            tpu.VMEM((c.markov_rank, VOCAB), jnp.bfloat16),  # w2t_buf
            tpu.VMEM((2, R, 16, c.markov_rank), jnp.bfloat16),  # w1_blk
            tpu.VMEM((16, hidden), jnp.bfloat16),  # embed_blk
            tpu.VMEM((R, ROW_PACKED, 128), jnp.float32),  # bcast_buf
            tpu.VMEM((2, R, 16, 2 * c.head_dim), jnp.float32),  # rope_blk
            tpu.VMEM((2, window, 2 * c.head_dim), jnp.bfloat16),  # ring_vmem
            tpu.VMEM((TT, SHARD_VOCAB), jnp.float32),  # logits_vmem: verify logits, then LM logits (rows half T + r)
            tpu.VMEM((T, CHUNK), jnp.float32),  # fc_part
            tpu.VMEM((R, 128), jnp.int32),  # tokens_v
            tpu.VMEM((1, 8, packed, 128), jnp.float32),  # stage (one slot: a reduction's gather needs every
            tpu.VMEM((1, 8, packed, 128), jnp.float32),  # local_recv   peer past the previous one)
            tpu.VMEM((1, 2, packed, 128), jnp.float32),  # host_packed
            tpu.VMEM((1, 8, packed, 128), jnp.float32),  # gather_recv
            tpu.VMEM((2, GROUP, R, 128), jnp.int32),  # tiny_recv
            tpu.VMEM((2, T, 128), jnp.int32),  # argmax_send (group-major)
            tpu.VMEM((RANKS, T, 128), jnp.int32),  # argmax_recv
            tpu.VMEM((T, 2 * c.head_dim), jnp.float32),  # newkv_buf (FP32, BF16 values: aligned pair reads)
            tpu.VMEM((T, hidden), jnp.bfloat16),  # x_ref: the block rows' hidden state
            tpu.VMEM((T, hidden), jnp.bfloat16),  # ctx_ref: the normed context features
            tpu.VMEM((T, hidden), jnp.bfloat16),  # h_ref: normed rows (projection inputs)
            tpu.VMEM((T, HEADS * c.head_dim), jnp.float32),  # q_ref (FP32: 8-row aligned pair reads)
            tpu.VMEM((R, 16, 2 * c.head_dim), jnp.bfloat16),  # blk_ref: each request's block K/V rows (padded)
            tpu.VMEM((T, HEADS * c.head_dim), jnp.float32),  # att_ref: attention outputs
            tpu.VMEM((-(-R // 8) * 8, window), jnp.int32),  # allowed_ref: context mask (whole 8-row blocks)
            tpu.VMEM((2, 2, 128, 2 * c.head_dim), jnp.bfloat16),  # slab_buf: new-row slabs on their way out
            tpu.SemaphoreType.DMA((dma_sems,)),
            tpu.SemaphoreType.DMA((len(SMALL_NAMES),)),
            tpu.SemaphoreType.DMA((2 * SEMS_PER_SLOT,)),
            tpu.SemaphoreType.DMA((2 * SEMS_PER_SLOT,)),
        )
        cache_index = 1 + 4 + len(WEIGHT_NAMES)
        slabs_shape = (R, c.layers, 2, 128, 2 * c.head_dim)
        tokens, positions_out, cache_out = pl.pallas_call(
            body,
            name="dspark_dp2_fused_draft",
            out_shape=(
                jax.ShapeDtypeStruct((2, R, 128), jnp.int32),
                jax.ShapeDtypeStruct((2, R, window), jnp.int32),
                jax.ShapeDtypeStruct(slabs_shape if slab_outputs else cache.shape, cache.dtype),
            ),
            grid_spec=tpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[pl.BlockSpec(memory_space=tpu.HBM) for _ in range(4 + len(WEIGHT_NAMES) + 1)],
                out_specs=[pl.BlockSpec(memory_space=tpu.HBM) for _ in range(3)],
                scratch_shapes=scratch,
            ),
            input_output_aliases={} if slab_outputs else {cache_index: 2},
            compiler_params=tpu.CompilerParams(collective_id=25, vmem_limit_bytes=64 * 1024**2),
        )(scalars, aux, positions, logits, previous, *[weights[name] for name in WEIGHT_NAMES], cache)
        if slab_outputs:
            cache_out = _commit_slabs(scalars, cache_out, cache, block)
        return tokens.reshape(RT, 128), cache_out[None], positions_out.reshape(1, RT, window)

    program = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P(), P("tp"), P(), P(), P(), P()),
            out_specs=(P(), P("tp"), P()),
            check_vma=False,
        ),
        donate_argnums=(1,),
    )

    def fused_draft(weights, cache, positions, aux, logits, previous, position, forced_count, forced_anchor=None):
        if forced_anchor is None:
            forced_anchor = jnp.full_like(position, -1)
        return program(weights, cache, positions, aux, logits, previous, position, forced_count, forced_anchor)

    return fused_draft
