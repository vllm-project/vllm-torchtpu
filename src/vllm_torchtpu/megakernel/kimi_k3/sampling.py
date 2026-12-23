# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Token choice on the K3 decoder's vocabulary-sharded logits, inside its ops.

Every function runs inside ``shard_map`` over the 32-rank ``tp`` axis on this
rank's logits ``[rows, V / 32]`` and returns replicated results: all ranks
reach the same tokens through collectives and deterministic draws.

- :func:`greedy`: the argmax (the first shard holding the maximum on ties).
- :func:`sample_rows`: independent rows (a plain batch step): each row's
  token drawn from its temperature / top-k / top-p distribution.
- :func:`accept_rows`: one sequence's verify rows (DSpark): exact rejection
  sampling of the draft's (deterministic) proposals, then the bonus token
  (``kernels.dspark.nucleus_accept``).

Sampled rows need ``temperature > 0``; callers select :func:`greedy` for
greedy rows. Top-p and top-k act on the ``CANDIDATES`` largest logits of each
rank (exact unless the nucleus needs more than that many tokens of one rank).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from vllm_torchtpu.megakernel.kimi_k3.program import TP_SIZE, kernel_modules

AXIS = "tp"
CANDIDATES = 128


def _nucleus_accept():
    (dspark,) = kernel_modules("dspark")
    return dspark.nucleus_accept


def _flat_gather32(packet: jax.Array) -> jax.Array:
    """``[TP_SIZE, n]`` all-gather of an FP32 ``[n]`` packet: an entry
    barrier, then this rank's ``[8 * ceil(n / 1024), 128]`` tile to every
    peer of the 32."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.common import collectives32

    (n,) = packet.shape
    sublanes = 8 * pl.cdiv(n, 8 * 128)
    if n <= 128:
        tile = jnp.zeros((8, 128), jnp.float32).at[0, :n].set(packet)
    else:
        tile = jnp.pad(packet, (0, sublanes * 128 - n)).reshape(sublanes, 128)

    def body(tile_ref, out_ref, sends, recvs):
        rank = jax.lax.axis_index(AXIS)
        collectives32.barrier()
        out_ref[rank] = tile_ref[...]
        copies = [
            pltpu.make_async_remote_copy(
                out_ref.at[rank],
                out_ref.at[rank],
                sends.at[o],
                recvs.at[o],
                device_id=(rank ^ o,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for o in range(1, TP_SIZE)
        ]
        for item in copies:
            item.start()
        for item in copies:
            item.wait()

    gathered = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((TP_SIZE, sublanes, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=(
            pltpu.SemaphoreType.DMA((TP_SIZE,)),
            pltpu.SemaphoreType.DMA((TP_SIZE,)),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=27),
        name="greedy_flat_gather",
    )(tile)
    if n <= 128:
        return gathered[:, 0, :n]
    return gathered.reshape(TP_SIZE, sublanes * 128)[:, :n]


def _argmax_carrying(values: jax.Array, axis: int, carried=()):
    """``(maximum, argmax, *carried at argmax)`` along ``axis`` as one variadic
    reduction with ``jnp.argmax``'s reducer and identity (a NaN wins, then the
    lowest index of equal values), so the index is ``jnp.argmax``'s. The
    maximum is the reducer's value: equal to the element at the index, up to
    the sign of a zero and a NaN's payload."""

    def reducer(op, acc):
        (op_value, op_index, *op_rest), (acc_value, acc_index, *acc_rest) = op, acc
        pick_value = (op_value > acc_value) | (op_value != op_value)
        pick_index = pick_value | ((op_value == acc_value) & (op_index < acc_index))
        return (
            jnp.where(pick_value, op_value, acc_value),
            jnp.where(pick_index, op_index, acc_index),
            *(jnp.where(pick_index, a, b) for a, b in zip(op_rest, acc_rest)),
        )

    index = jax.lax.broadcasted_iota(jnp.int32, values.shape, axis)
    inits = (
        jnp.array(-jnp.inf, values.dtype),
        jnp.array(0, jnp.int32),
        *(jnp.array(0, c.dtype) for c in carried),
    )
    return jax.lax.reduce((values, index, *carried), inits, reducer, (axis,))


def _take_entries(values: jax.Array, entries: jax.Array) -> jax.Array:
    """``jnp.take_along_axis(values, entries[:, None], axis=1)[:, 0]`` of int32
    ``values`` ``[n, m]`` as one masked sum: a negative entry wraps once, one
    still outside ``0..m-1`` takes the int32 minimum (take_along_axis's fill)."""
    width = values.shape[1]
    entries = jnp.where(entries < 0, entries + width, entries)
    hit = jnp.arange(width)[None, :] == entries[:, None]
    taken = jnp.sum(jnp.where(hit, values, 0), axis=1)
    return jnp.where(
        (entries >= 0) & (entries < width), taken, jnp.iinfo(jnp.int32).min
    )


def greedy(
    local_logits: jax.Array, flat_gather: bool = False, one_reduce: bool = False
) -> jax.Array:
    """``[rows]`` int32 argmax over the full vocabulary. ``flat_gather``:
    gather the packets with :func:`_flat_gather32` (K3.1's single verify and
    ``KernelConfig.verify_flat_gather_shapes``). ``one_reduce``
    (``KernelConfig.verify_greedy_reduce_shapes``): each argmax and the value
    or id it selects come from one reduction (:func:`_argmax_carrying`), not an
    argmax and a ``take_along_axis`` (six small XLA ops each); the maxima only
    meet in the ranks' argmax, where a zero's sign and a NaN's payload do not
    count, so the ids are the same."""
    rows, width = local_logits.shape
    rank = jax.lax.axis_index(AXIS)
    if one_reduce:
        local_max, local_id = _argmax_carrying(local_logits, 1)
    else:
        local_id = jnp.argmax(local_logits, axis=1).astype(jnp.int32)
        local_max = jnp.take_along_axis(local_logits, local_id[:, None], axis=1)[:, 0]
    global_id = local_id + rank * width
    if (
        rows > 0
        and local_logits.dtype in (jnp.float32, jnp.bfloat16)
        and width * TP_SIZE <= 2**24
    ):
        # These IDs are exact in FP32. A flat payload lowers to one TPU
        # all-reduce; the differently typed tuple requires two collectives.
        packet = jnp.concatenate(
            (local_max.astype(jnp.float32), global_id.astype(jnp.float32))
        )
        if flat_gather and TP_SIZE == 32:
            gathered = _flat_gather32(packet).reshape(-1, 2, rows)
        else:
            gathered = jax.lax.all_gather(packet, AXIS, axis=0, tiled=True).reshape(
                -1, 2, rows
            )
        maxima, ids = gathered[:, 0], gathered[:, 1].astype(jnp.int32)
    else:
        maxima, ids = jax.lax.all_gather(
            (local_max, global_id), AXIS, axis=0
        )  # [ranks, rows]
    if one_reduce:
        return _argmax_carrying(maxima, 0, (ids,))[2]
    winner = jnp.argmax(maxima, axis=0)
    return jnp.take_along_axis(ids, winner[None], axis=0)[0]


def top2(local_logits: jax.Array) -> jax.Array:
    """``[rows, 2]`` FP32: each row's top vocabulary id over the full
    vocabulary and the gap between its two largest logits (a check's
    near-tie measure)."""
    rows, width = local_logits.shape
    rank = jax.lax.axis_index(AXIS)
    values, ids = jax.lax.top_k(local_logits.astype(jnp.float32), 2)
    values = jax.lax.all_gather(values, AXIS, axis=1, tiled=True)
    ids = jax.lax.all_gather(ids + rank * width, AXIS, axis=1, tiled=True)
    best, order = jax.lax.top_k(values, 2)
    first = jnp.take_along_axis(ids, order[:, :1], axis=1)[:, 0]
    return jnp.stack((first.astype(jnp.float32), best[:, 0] - best[:, 1]), axis=1)


def _local_top_k(logits):
    """Exact top-128 via two narrower selections, with a single top_k's tie order.

    A discarded entry already has 128 earlier/better entries in its half, so
    cannot belong to the global top-128. Concatenating contiguous halves keeps
    lower vocabulary IDs first on ties in the final selection.
    """
    rows, width = logits.shape
    # Below 16 rows one top_k is cheaper than the split/merge's extra layout work.
    if rows < 16 or width < 2048 or width % 2:
        return jax.lax.top_k(logits, CANDIDATES)
    values, indices = jax.lax.top_k(logits.reshape(rows * 2, width // 2), CANDIDATES)
    indices = indices.reshape(rows, 2, CANDIDATES) + (
        jnp.arange(2, dtype=jnp.int32)[None, :, None] * (width // 2)
    )
    values, selected = jax.lax.top_k(values.reshape(rows, 2 * CANDIDATES), CANDIDATES)
    indices = jnp.take_along_axis(
        indices.reshape(rows, 2 * CANDIDATES), selected, axis=1
    )
    return values, indices


def _local_candidates(local_logits, temperature):
    """Local normalizer and stable candidates, with global vocabulary IDs."""
    _, width = local_logits.shape
    scaled = local_logits.astype(jnp.float32) / temperature[:, None]
    local_max = jnp.max(scaled, axis=1)
    local_lse = jnp.log(jnp.sum(jnp.exp(scaled - local_max[:, None]), axis=1))
    values, ids = _local_top_k(scaled)
    ids = ids.astype(jnp.int32) + jax.lax.axis_index(AXIS) * width
    return local_max, local_lse, values, ids


def _limit_candidates(values, top_k):
    # Keep ties at the k-th largest value, matching vLLM's sampler.
    def limit(values):
        ordered = -jnp.sort(-values, axis=1)
        k = jnp.clip(top_k, 1, values.shape[1])
        threshold = jnp.take_along_axis(ordered, (k - 1)[:, None], axis=1)
        return jnp.where((top_k > 0)[:, None] & (values < threshold), -jnp.inf, values)

    # Keep this outside vmap: disabled top-k must skip its sort.
    return jax.lax.cond(jnp.any(top_k > 0), limit, lambda v: v, values)


def _candidates(local_logits, temperature, top_k):
    """Every rank's ``CANDIDATES`` largest tempered logits, gathered:
    ``(values [rows, n], ids [rows, n], lse [rows])``, top-k applied."""
    rows, width = local_logits.shape
    local_max, local_lse, values, ids = _local_candidates(local_logits, temperature)
    # Vocabulary IDs are exact in FP32; one flat packet avoids four
    # collectives and per-row payload padding. Preserve rank-major order.
    if width * TP_SIZE <= 2**24:
        packet = jnp.concatenate(
            (
                local_max,
                local_lse,
                values.reshape(-1),
                ids.astype(jnp.float32).reshape(-1),
            )
        )
        packet = jax.lax.all_gather(packet, AXIS, axis=0)
        maxima, lses = packet[:, :rows], packet[:, rows : 2 * rows]
        values = packet[:, 2 * rows : 2 * rows + rows * CANDIDATES].reshape(
            -1, rows, CANDIDATES
        )
        ids = (
            packet[:, 2 * rows + rows * CANDIDATES :]
            .astype(jnp.int32)
            .reshape(-1, rows, CANDIDATES)
        )
    else:
        maxima, lses, values, ids = jax.lax.all_gather(
            (local_max, local_lse, values, ids), AXIS, axis=0
        )
    best = jnp.max(maxima, axis=0)
    lse = best + jnp.log(jnp.sum(jnp.exp(maxima - best[None] + lses), axis=0))
    ranks = maxima.shape[0]
    values = jnp.transpose(values, (1, 0, 2)).reshape(rows, ranks * CANDIDATES)
    ids = jnp.transpose(ids, (1, 0, 2)).reshape(rows, ranks * CANDIDATES)
    return _limit_candidates(values, top_k), ids, lse


def _request_candidates(local_logits, temperature, top_k):
    """Exchange only the request assigned to this rank; preserve source order.

    Rank r samples request r % requests. Each sender supplies that request's
    local candidates to r through all-to-all, rather than replicating every
    request's candidates on every rank. Duplicate owners keep the exchange
    uniform; only the first `requests` decisions are subsequently used.
    """
    requests, rows, width = local_logits.shape
    maximum, lse, values, ids = _local_candidates(
        local_logits.reshape(requests * rows, width), jnp.repeat(temperature, rows)
    )
    fields = 2 + 2 * CANDIDATES
    packet = jnp.concatenate(
        (maximum[:, None], lse[:, None], values, ids.astype(jnp.float32)), axis=1
    ).reshape(requests, rows, fields)
    packet = jnp.broadcast_to(
        packet[None], (TP_SIZE // requests, requests, rows, fields)
    ).reshape(TP_SIZE, rows, fields)
    packet = jax.lax.all_to_all(packet, AXIS, split_axis=0, concat_axis=0, tiled=True)
    maxima, lses = packet[:, :, 0], packet[:, :, 1]
    best = jnp.max(maxima, axis=0)
    lse = best + jnp.log(jnp.sum(jnp.exp(maxima - best[None] + lses), axis=0))
    values = packet[:, :, 2 : 2 + CANDIDATES].transpose(1, 0, 2).reshape(rows, -1)
    ids = packet[:, :, 2 + CANDIDATES :].astype(jnp.int32)
    ids = ids.transpose(1, 0, 2).reshape(rows, -1)
    request = jax.lax.axis_index(AXIS) % requests
    values = _limit_candidates(values, jnp.full((rows,), top_k[request], jnp.int32))
    return values, ids, lse


def mask_logits(local_logits: jax.Array, mask: jax.Array, rank: jax.Array) -> jax.Array:
    """``rank``'s ``[rows, V / 32]`` logits with its disallowed tokens masked.

    ``mask`` is ``[rows, vocab_words]`` int32: bit ``j`` of word ``w`` is the
    allowed-ness of token ``32 * w + j`` (1: allowed; xgrammar's
    ``allocate_token_bitmask``), so rank ``r``'s logits take words
    ``[r * V / 32 / 32, (r + 1) * V / 32 / 32)``. Disallowed logits take a
    large finite value rather than -inf: a rank whose whole shard is
    disallowed (a narrow schema can allow tokens of a single shard) would
    otherwise give NaN local normalizers that poison the global softmax of
    :func:`sample_rows`.
    """
    rows, width = local_logits.shape
    local = jax.lax.dynamic_index_in_dim(
        mask.reshape(rows, TP_SIZE, width // 32), rank, axis=1, keepdims=False
    )
    allowed = ((local[:, :, None] >> jnp.arange(32, dtype=jnp.int32)) & 1) != 0
    return jnp.where(allowed.reshape(rows, width), local_logits, -1e30)


def apply_grammar_mask(local_logits: jax.Array, mask: jax.Array) -> jax.Array:
    """Mask each row's disallowed tokens (:func:`mask_logits` at this rank)."""
    return mask_logits(local_logits, mask, jax.lax.axis_index(AXIS))


def uniforms(seed: jax.Array, position: jax.Array, rows: int) -> jax.Array:
    """``[rows, 2]`` uniforms for one step of a sequence: a function of its
    seed and the step's (first row's) position, identical on every rank."""
    key = jax.random.fold_in(jax.random.PRNGKey(seed.astype(jnp.uint32)), position)
    return jax.random.uniform(key, (rows, 2), jnp.float32)


def sample_rows(local_logits, temperature, top_p, top_k, seeds, positions) -> jax.Array:
    """``[rows]`` int32: row r drawn from its own distribution (per-row
    ``temperature > 0``, ``top_p``, ``top_k``, ``seeds``, ``positions``)."""
    accept = _nucleus_accept()
    values, ids, lse = _candidates(local_logits, temperature, top_k)
    # [rows, 1, 2]
    draws = jax.vmap(lambda seed, position: uniforms(seed, position, 1))(
        seeds, positions
    )

    def one(values, ids, lse, top_p, draw):
        _, token = accept(
            values[None],
            ids[None],
            lse[None],
            jnp.full((1,), -1, jnp.int32),
            jnp.int32(0),
            top_p,
            draw,
        )
        return token

    return jax.vmap(one)(values, ids, lse, top_p, draws)


def accept_rows(
    local_logits, drafts, forced_count, temperature, top_p, top_k, seed, position
):
    """``(count, bonus)`` for one sequence's verify rows: ``drafts[k]`` the
    draft verified at row k (-1: none), scalar sampling parameters,
    ``forced_count >= 0`` to fix the count (the bonus then from row count)."""
    rows = local_logits.shape[0]
    accept = _nucleus_accept()
    values, ids, lse = _candidates(
        local_logits,
        jnp.full((rows,), temperature, jnp.float32),
        jnp.full((rows,), top_k, jnp.int32),
    )
    return accept(
        values, ids, lse, drafts, forced_count, top_p, uniforms(seed, position, rows)
    )


def accept_batched(
    local_logits, drafts, forced_count, temperature, top_p, top_k, seed, position
):
    """Independent, identically seeded acceptance with replicated decisions.

    Large supported batches distribute candidate sorting by request. Small
    batches and other shapes use the replicated candidate exchange.
    """
    requests, rows, width = local_logits.shape
    if (
        1 < requests <= TP_SIZE
        and TP_SIZE % requests == 0
        and requests * rows >= 16
        and width * TP_SIZE <= 2**24
    ):
        values, ids, lse = _request_candidates(local_logits, temperature, top_k)
        request = jax.lax.axis_index(AXIS) % requests
        count, bonus = _nucleus_accept()(
            values,
            ids,
            lse,
            drafts[request],
            forced_count[request],
            top_p[request],
            uniforms(seed[request], position[request], rows),
        )
        decisions = jax.lax.all_gather(jnp.stack((count, bonus)), AXIS)[:requests]
        return decisions[:, 0], decisions[:, 1]
    values, ids, lse = _candidates(
        local_logits.reshape(requests * rows, width),
        jnp.repeat(temperature, rows),
        jnp.repeat(top_k, rows),
    )
    draws = jax.vmap(lambda seed, pos: uniforms(seed, pos, rows))(seed, position)
    return jax.vmap(_nucleus_accept())(
        values.reshape(requests, rows, -1),
        ids.reshape(requests, rows, -1),
        lse.reshape(requests, rows),
        drafts,
        forced_count,
        top_p,
        draws,
    )


def _umulhi(a, b):
    """High 32 bits of the uint32 products ``a * b``."""
    a_lo, a_hi = a & 0xFFFF, a >> 16
    b_lo, b_hi = b & 0xFFFF, b >> 16
    low, middle_a, middle_b = a_lo * b_lo, a_hi * b_lo, a_lo * b_hi
    carry = (low >> 16) + (middle_a & 0xFFFF) + (middle_b & 0xFFFF)
    return a_hi * b_hi + (middle_a >> 16) + (middle_b >> 16) + (carry >> 16)


def philox_uniform(seed: jax.Array, offset: jax.Array) -> jax.Array:
    """Upstream vLLM's ``tl_rand32(seed, offset, includes_zero=False)``."""
    k0 = jnp.asarray(seed).astype(jnp.uint32)
    c0 = jnp.asarray(offset).astype(jnp.uint32)
    c0, k0 = jnp.broadcast_arrays(c0, k0)
    c1 = c2 = c3 = k1 = jnp.zeros_like(c0)
    round_a, round_b = jnp.uint32(0xD2511F53), jnp.uint32(0xCD9E8D57)
    for _ in range(10):
        old_c0, old_c2 = c0, c2
        c0 = _umulhi(round_b, old_c2) ^ c1 ^ k0
        c2 = _umulhi(round_a, old_c0) ^ c3 ^ k1
        c1, c3 = round_b * old_c2, round_a * old_c0
        k0, k1 = k0 + jnp.uint32(0x9E3779B9), k1 + jnp.uint32(0xBB67AE85)
    bits = jax.lax.bitcast_convert_type(c0, jnp.int32)
    bits = jnp.where(bits < 0, -bits - 1, bits)
    smallest = 4.6566127342e-10
    return jnp.maximum(bits.astype(jnp.float32) * smallest, smallest)


def _gathered_lse(maxima, sums):
    best = jnp.max(maxima, axis=0)
    return best + jnp.log(jnp.sum(jnp.exp(maxima - best[None]) * sums, axis=0))


def _order_keys(values):
    """UINT32 keys that order like the FP32 ``values`` (-0.0 as 0.0)."""
    bits = jax.lax.bitcast_convert_type(jnp.where(values == 0, 0.0, values), jnp.int32)
    bits = jnp.where(bits < 0, ~bits, bits | jnp.int32(-(2**31)))
    return jax.lax.bitcast_convert_type(bits, jnp.uint32)


def _first_key_below(keys, weights, limit, all_ranks=False):
    """Each row's smallest key ``t`` with ``sum(weights[keys > t]) < limit``,
    summed over every rank's keys when ``all_ranks``."""
    key = jnp.zeros(keys.shape[:1], jnp.uint32)
    steps = jnp.arange(1, 16, dtype=jnp.uint32)
    for shift in range(28, -1, -4):
        thresholds = key[:, None] + (steps << shift)[None] - jnp.uint32(1)
        above = keys[:, None, :] > thresholds[:, :, None]
        mass = jnp.sum(jnp.where(above, weights[:, None, :], 0.0), axis=2)
        if all_ranks:
            mass = _gather(mass.reshape(-1)).sum(0).reshape(mass.shape)
        digit = jnp.sum(mass >= limit[:, None], axis=1).astype(jnp.uint32)
        key = key + (digit << shift)
    return key


def _exact_floor(scaled, top_p, top_k):
    """Each row's smallest logit in vLLM's top-k then top-p set, from all logits."""
    rows = scaled.shape[0]
    keys = _order_keys(scaled)
    cut = top_k > 0
    kth = jax.lax.cond(
        jnp.any(cut),
        lambda: _first_key_below(
            keys,
            jnp.ones_like(scaled),
            jnp.clip(top_k, 1, scaled.shape[1] * TP_SIZE).astype(jnp.float32),
            all_ranks=True,
        ),
        lambda: jnp.zeros_like(keys[:, 0]),
    )
    values = jnp.where(cut[:, None] & (keys < kth[:, None]), -jnp.inf, scaled)
    local_max = jnp.max(values, axis=1)
    shift = jnp.where(local_max > -jnp.inf, local_max, 0.0)
    sums = jnp.sum(jnp.exp(values - shift[:, None]), axis=1)
    gathered = _gather(jnp.concatenate((local_max, sums)))
    lse = _gathered_lse(gathered[:, :rows], gathered[:, rows:])
    floor = _first_key_below(
        keys, jnp.exp(values - lse[:, None]), top_p, all_ranks=True
    )
    floor = jnp.where(top_p < 1.0, floor, jnp.uint32(0))
    keep = (keys >= floor[:, None]) & (values > -jnp.inf)
    return jnp.min(_gather(jnp.min(jnp.where(keep, values, jnp.inf), axis=1)), axis=0)


def _target_floor(scaled, sampled, top_p, top_k):
    """Each row's smallest logit in vLLM's top-k then top-p set, else -inf."""
    limited = sampled & ((top_p < 1.0) | (top_k > 0))

    def restrict(scaled):
        rows = scaled.shape[0]
        local_max = jnp.max(scaled, axis=1)
        local_lse = jnp.log(jnp.sum(jnp.exp(scaled - local_max[:, None]), axis=1))
        keys = _order_keys(scaled)
        cut = _first_key_below(
            keys, jnp.ones_like(scaled), jnp.full((rows,), CANDIDATES, jnp.float32)
        )
        above = keys > cut[:, None]
        slot = jnp.where(above, jnp.cumsum(above, axis=1, dtype=jnp.int32) - 1, -1)
        slots = jnp.arange(CANDIDATES, dtype=jnp.int32)
        picked = jnp.max(
            jnp.where(
                slot[:, None, :] == slots[None, :, None], scaled[:, None, :], -jnp.inf
            ),
            axis=2,
        )
        bits = jax.lax.bitcast_convert_type(cut, jnp.int32)
        bits = jnp.where(bits < 0, bits & jnp.int32(2**31 - 1), ~bits)
        kth = jax.lax.bitcast_convert_type(bits, jnp.float32)
        count = jnp.sum(above, axis=1)
        values = jnp.where(slots[None] < count[:, None], picked, kth[:, None])
        gathered = _gather(jnp.concatenate((local_max, local_lse, values.reshape(-1))))
        maxima, lses = gathered[:, :rows], gathered[:, rows : 2 * rows]
        best = jnp.max(maxima, axis=0)
        lse = best + jnp.log(jnp.sum(jnp.exp(maxima - best[None] + lses), axis=0))
        values = gathered[:, 2 * rows :].reshape(TP_SIZE, rows, CANDIDATES)
        sent_min = jnp.min(values, axis=2).T
        values = jnp.transpose(values, (1, 0, 2)).reshape(rows, TP_SIZE * CANDIDATES)
        keys = _order_keys(values)
        cut = top_k > 0
        # Keep ties at the k-th largest value, matching vLLM's sampler.
        kth = jax.lax.cond(
            jnp.any(cut),
            lambda: _first_key_below(
                keys,
                jnp.ones_like(values),
                jnp.clip(top_k, 1, values.shape[1]).astype(jnp.float32),
            ),
            lambda: jnp.zeros_like(keys[:, 0]),
        )
        values = jnp.where(cut[:, None] & (keys < kth[:, None]), -jnp.inf, values)
        lse = jnp.where(cut, jax.nn.logsumexp(values, axis=1), lse)
        floor = _first_key_below(keys, jnp.exp(values - lse[:, None]), top_p)
        floor = jnp.where(top_p < 1.0, floor, jnp.uint32(0))
        keep = (keys >= floor[:, None]) & (values > -jnp.inf)
        threshold = jnp.min(jnp.where(keep, values, jnp.inf), axis=1)
        # Each rank sent its largest values, so a rank whose smallest one is below
        # the k-th value (or the floor) sent every token of the row's set.
        kept_min = jnp.min(jnp.where(values > -jnp.inf, values, jnp.inf), axis=1)
        bound = jnp.where(cut, kept_min, threshold)
        exact = ~limited | jnp.all(sent_min < bound[:, None], axis=1)
        threshold = jax.lax.cond(
            jnp.all(exact),
            lambda: threshold,
            lambda: jnp.where(exact, threshold, _exact_floor(scaled, top_p, top_k)),
        )
        return jnp.where(limited, threshold, -jnp.inf)

    return jax.lax.cond(
        jnp.any(limited),
        restrict,
        lambda s: jnp.full(s.shape[:1], -jnp.inf, jnp.float32),
        scaled,
    )


def _gather(packet):
    """``[TP_SIZE, n]`` all-gather of an FP32 ``[n]`` packet."""
    if TP_SIZE == 32:
        return _flat_gather32(packet)
    return jax.lax.all_gather(packet, AXIS, axis=0)


def block_verify(
    local_logits,
    draft_scores,
    tokens,
    positions,
    modes,
    parameters,
    *,
    synthetic_rates=None,
):
    """Upstream vLLM's block verification of probabilistic drafts.

    As ``rejection_sample_method="block"`` in
    ``vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py``; greedy
    rows take the target argmax.

    Args:
        local_logits: ``[requests * rows, V / 32]`` target logits.
        draft_scores: ``[requests, rows - 1, V / 32]`` draft logits.
        tokens: ``[requests, rows]`` the anchor, then the drafts.
        positions: ``[requests]`` the anchor positions.
        modes: ``[requests]``, 0 for placeholder drafts.
        parameters: temperature, top-p, top-k and seed per request.
        synthetic_rates: forced counts, as in :func:`verify_acceptance`.

    Returns:
        ``[requests, 2]`` accepted count and bonus token, replicated.
    """
    (dspark,) = kernel_modules("dspark")
    requests, rows = tokens.shape
    width = local_logits.shape[-1]
    temperature, top_p, top_k, seed = parameters
    sampled = temperature > 0
    rank = jax.lax.axis_index(AXIS)
    raw = local_logits.astype(jnp.float32)
    safe = jnp.where(sampled, temperature, 1.0)
    scaled = raw / jnp.repeat(safe, rows)[:, None]
    floor = _target_floor(
        scaled,
        jnp.repeat(sampled, rows),
        jnp.repeat(top_p, rows),
        jnp.repeat(top_k, rows),
    )
    target = jnp.where(scaled < floor[:, None], -jnp.inf, scaled).reshape(
        requests, rows, width
    )
    draft = draft_scores.astype(jnp.float32) / safe[:, None, None]
    drafts = jnp.where(modes[:, None] != 0, tokens[:, 1:], -1)
    valid = drafts >= 0
    ids = jax.lax.broadcasted_iota(jnp.int32, (1, 1, width), 2) + rank * width
    hit = ids == drafts[:, :, None]

    t_max = jnp.max(target, axis=2)
    s_max = jnp.max(draft, axis=2)
    # A rank can hold no token of a row's top-k or top-p set.
    t_shift = jnp.where(t_max > -jnp.inf, t_max, 0.0)
    stats = (
        t_max,
        jnp.sum(jnp.exp(target - t_shift[:, :, None]), axis=2),
        s_max,
        jnp.sum(jnp.exp(draft - s_max[:, :, None]), axis=2),
        jnp.max(jnp.where(hit, target[:, :-1], -jnp.inf), axis=2),
        jnp.max(jnp.where(hit, draft, -jnp.inf), axis=2),
    )
    gathered = _gather(jnp.concatenate([value.reshape(-1) for value in stats]))
    full, short = requests * rows, requests * (rows - 1)
    sizes = (full, full, short, short, short, short)
    t_max, t_sum, s_max, s_sum, t_at, s_at = (
        gathered[:, sum(sizes[:k]) : sum(sizes[: k + 1])] for k in range(6)
    )
    target_lse = _gathered_lse(t_max, t_sum).reshape(requests, rows)
    draft_lse = _gathered_lse(s_max, s_sum).reshape(requests, rows - 1)
    target_logp = jnp.max(t_at, axis=0).reshape(requests, rows - 1)
    draft_logp = jnp.max(s_at, axis=0).reshape(requests, rows - 1) - draft_lse
    target_logp = target_logp - target_lse[:, :-1]
    log_p, cumulative = jnp.zeros((requests,), jnp.float32), []
    for j in range(rows - 1):
        step = jnp.minimum(log_p + (target_logp[:, j] - draft_logp[:, j]), 0.0)
        log_p = jnp.where(valid[:, j], step, log_p)
        cumulative.append(log_p)
    cumulative = jnp.stack(cumulative, axis=1)
    log_p_before = jnp.concatenate(
        (jnp.zeros((requests, 1), jnp.float32), cumulative[:, :-1]), axis=1
    )

    target_logprobs = target[:, :-1] - target_lse[:, :-1, None]
    draft_logprobs = draft - draft_lse[:, :, None]
    mass = jnp.sum(
        jnp.maximum(
            jnp.exp(log_p_before)[:, :, None] * jnp.exp(target_logprobs)
            - jnp.exp(draft_logprobs),
            0.0,
        ),
        axis=2,
    )
    mass = jnp.where(valid & (jnp.arange(rows - 1)[None, :] >= 1), mass, 0.0)
    shifted = target_logprobs + log_p_before[:, :, None]
    ratio = jnp.exp(draft_logprobs - shifted)
    residual = jnp.where(ratio < 1.0, shifted + jnp.log1p(-ratio), -jnp.inf)
    residual = jnp.where(valid[:, :, None], residual, target[:, :-1])
    candidates = jnp.concatenate((residual, target[:, -1:]), axis=1)
    row_positions = positions[:, None] + jnp.arange(rows, dtype=jnp.int32)[None, :]
    noise = dspark.gumbel(
        dspark.noise_key(seed[:, None], row_positions)[:, :, None], ids
    )
    candidates = jnp.where(
        sampled[:, None, None],
        candidates + noise,
        raw.reshape(requests, rows, width),
    )
    local_id = jnp.argmax(candidates, axis=2).astype(jnp.int32)
    local_best = jnp.take_along_axis(candidates, local_id[:, :, None], axis=2)[:, :, 0]
    winners = (mass, local_best, (local_id + rank * width).astype(jnp.float32))
    gathered = _gather(jnp.concatenate([value.reshape(-1) for value in winners]))
    mass, maxima, winners = (
        gathered[:, :short],
        gathered[:, short : short + full],
        gathered[:, short + full :],
    )
    mass = jnp.sum(mass, axis=0).reshape(requests, rows - 1)
    winner_rank = jnp.argmax(maxima, axis=0)
    winners = jnp.take_along_axis(winners.astype(jnp.int32), winner_rank[None], axis=0)[
        0
    ].reshape(requests, rows)

    uniform = philox_uniform(seed[:, None], row_positions[:, :-1])
    joint = jnp.exp(cumulative)
    next_mass = jnp.concatenate(
        (mass[:, 1:], jnp.zeros((requests, 1), jnp.float32)), axis=1
    )
    next_valid = jnp.concatenate((valid[:, 1:], jnp.zeros((requests, 1), bool)), axis=1)
    denominator = next_mass + 1.0 - joint
    positive = denominator > 0.0
    h = jnp.where(
        next_valid,
        jnp.where(positive, next_mass / jnp.where(positive, denominator, 1.0), 1.0),
        joint,
    )
    verifying = jnp.cumprod(valid.astype(jnp.int32), axis=1) > 0
    ends = jnp.where(
        verifying & (uniform <= h), jnp.arange(1, rows, dtype=jnp.int32)[None, :], 0
    )
    match = valid & (drafts == winners[:, :-1])
    greedy_count = jnp.min(
        jnp.where(match, rows - 1, jnp.arange(rows - 1)[None, :]), axis=1
    )
    count = jnp.where(sampled, jnp.max(ends, axis=1), greedy_count).astype(jnp.int32)
    if synthetic_rates is not None:
        drawn = jax.vmap(
            lambda seed, pos: dspark.synthetic_count(
                synthetic_rates[: rows - 1], seed, pos
            )
        )(seed, positions)
        count = jnp.where(modes == 0, 0, drawn).astype(jnp.int32)
    bonus = jnp.take_along_axis(winners, count[:, None], axis=1)[:, 0]
    return jnp.stack((count, bonus), axis=1)


def _forced_counts(rows, positions, modes, seed, synthetic_rates):
    """Each request's forced accepted count: 0 for placeholder drafts (mode 0), the
    synthetic draw under ``synthetic_rates``, else -1 (decided by the matches)."""
    forced = jnp.where(modes == 0, 0, -1).astype(jnp.int32)
    if synthetic_rates is not None:
        (dspark,) = kernel_modules("dspark")
        drawn = jax.vmap(
            lambda seed, pos: dspark.synthetic_count(
                synthetic_rates[: rows - 1], seed, pos
            )
        )(seed, positions)
        forced = jnp.where(modes == 0, 0, drawn).astype(jnp.int32)
    return forced


def draft_decided_acceptance(
    project,
    tokens,
    positions,
    modes,
    parameters,
    *,
    synthetic_rates=None,
    flat_gather=False,
    one_reduce=False,
):
    """:func:`verify_acceptance`'s ``[requests, 2]`` with the greedy decisions left
    to the DP2 draft, which takes the verify argmax itself
    (``KernelConfig.verify_lm_head_draft_shapes``): a greedy request's count is its
    forced count or -1 and its bonus -1, the draft's own matches and argmax deciding
    them as :func:`verify_acceptance` would. A step with sampled rows decides as
    :func:`verify_acceptance` on ``project()``'s logits (the verify's own
    projection), so the draft takes those decisions as forced."""
    requests, rows = tokens.shape
    temperature, _, _, seed = parameters
    forced = _forced_counts(rows, positions, modes, seed, synthetic_rates)
    greedy = jnp.stack((forced, jnp.full_like(forced, -1)), axis=1)
    if synthetic_rates is not None:  # greedy at any temperature (verify_acceptance)
        return greedy
    return jax.lax.cond(
        jnp.any(temperature > 0),
        lambda _: verify_acceptance(
            project(),
            tokens,
            positions,
            modes,
            parameters,
            flat_gather=flat_gather,
            one_reduce=one_reduce,
        ),
        lambda _: greedy,
        None,
    )


def verify_acceptance(
    local_logits,
    tokens,
    positions,
    modes,
    parameters,
    *,
    synthetic_rates=None,
    single=False,
    flat_gather=False,
    one_reduce=False,
):
    """Replicated [requests, 2] accepted-count/bonus before KDA state commit.

    Runs inside the verifier's shard_map. Preserve the drafter's lowest-rank,
    lowest-token greedy ties, per-request random draws and forced cold counts.
    Synthetic acceptance takes precedence over temperature, as in the drafter.
    ``one_reduce``: :func:`greedy`'s, and the bonus taken by one masked sum.
    """
    requests, rows = tokens.shape
    temperature, top_p, top_k, seed = parameters
    forced = _forced_counts(rows, positions, modes, seed, synthetic_rates)

    def greedy_decision(_):
        targets = greedy(local_logits, flat_gather, one_reduce).reshape(requests, rows)
        match = tokens[:, 1:] == targets[:, :-1]
        first = jnp.min(jnp.where(match, rows - 1, jnp.arange(rows - 1)), axis=1)
        count = jnp.where(forced >= 0, forced, first)
        if one_reduce:
            bonus = _take_entries(targets, count)
        else:
            bonus = jnp.take_along_axis(targets, count[:, None], axis=1)[:, 0]
        return jnp.stack((count, bonus), axis=1)

    if synthetic_rates is not None:
        return greedy_decision(None)

    def sampled_decision(_):
        drafts = jnp.concatenate(
            (tokens[:, 1:], jnp.full((requests, 1), -1, jnp.int32)), axis=1
        )
        safe_temperature = jnp.where(temperature > 0, temperature, 1.0)
        if single:
            count, bonus = accept_rows(
                local_logits,
                drafts[0],
                forced[0],
                safe_temperature[0],
                top_p[0],
                top_k[0],
                seed[0],
                positions[0],
            )
            selected = jnp.stack((count, bonus))[None]
        else:
            count, bonus = accept_batched(
                local_logits.reshape(requests, rows, -1),
                drafts,
                forced,
                safe_temperature,
                top_p,
                top_k,
                seed,
                positions,
            )
            selected = jnp.stack((count, bonus), axis=1)
        return jax.lax.cond(
            jnp.all(temperature > 0),
            lambda _: selected,
            lambda _: jnp.where(
                (temperature > 0)[:, None], selected, greedy_decision(None)
            ),
            None,
        )

    return jax.lax.cond(
        jnp.any(temperature > 0), sampled_decision, greedy_decision, None
    )
