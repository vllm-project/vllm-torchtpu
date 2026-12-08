# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-parallel LM head over the EP ranks.

Adapted from vllm-torchtpu #3522 (row exchange) and #3742 (Markov picks).
Rows are padded identically across participating ranks. Only completed logits
or (value, local ID) candidates cross ranks; the contraction is never split.
"""

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


def _dot(x, w):
    return jax.lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _exchange(x, axis):
    return jax.lax.all_to_all(x, axis, 0, 0, tiled=True)


def make_head(
    mesh,
    world: int,
    vocab: int,
    *,
    greedy: bool = False,
    fp32: bool = True,
    valid_vocab: int | None = None,
):
    """Map global [W*T,D], [V,D] to per-owner logits or first global IDs."""
    (axis,) = mesh.axis_names
    assert vocab % world == 0
    valid = vocab if valid_vocab is None else valid_vocab
    assert 0 < valid <= vocab
    shard = vocab // world

    def local(x: jax.Array, w: jax.Array) -> jax.Array:
        rows, width = x.shape
        every = _exchange(jnp.broadcast_to(x, (world, rows, width)), axis).reshape(
            -1, width
        )
        part = _dot(every, w).reshape(world, rows, shard)
        if not fp32:
            part = _bf16(part).astype(jnp.bfloat16)
        if not greedy:
            mine = _exchange(part, axis).transpose(1, 0, 2).reshape(rows, vocab)
            return mine[:, :valid]

        # The final slice may be partial, or wholly padding. Split at the
        # valid boundary without partition-id (unsupported by torch export).
        # All ranks compute a second candidate only for padded vocabularies.
        def candidates(scores):
            idx = jnp.argmax(scores, axis=-1).astype(jnp.int32)
            value = jnp.take_along_axis(scores, idx[..., None], axis=-1)[..., 0]
            return jnp.stack(
                (
                    jax.lax.bitcast_convert_type(value.astype(jnp.float32), jnp.int32),
                    idx,
                ),
                axis=-1,
            )

        full, tail = divmod(valid, shard)
        pairs = candidates(part)
        if tail:
            pairs = jnp.concatenate((pairs, candidates(part[:, :, :tail])), axis=-1)
        got = _exchange(pairs, axis)
        winners = got[:full, :, :2]
        if tail:
            winners = jnp.concatenate((winners, got[full : full + 1, :, 2:]), axis=0)
        values = jax.lax.bitcast_convert_type(winners[:, :, 0], jnp.float32)
        best = jnp.argmax(values, axis=0).astype(jnp.int32)
        return (
            best * shard + jnp.take_along_axis(winners[:, :, 1], best[None], axis=0)[0]
        )

    rows = P(axis, None)
    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(rows, rows),
        out_specs=P(axis) if greedy else rows,
        check_vma=False,
    )


def _bf16(values):
    # An explicit BF16 rounding that XLA keeps inside fusions, where a plain
    # cast pair may be dropped and leave an FP32 intermediate.
    return jax.lax.reduce_precision(values, exponent_bits=8, mantissa_bits=7)


def make_picks(
    mesh,
    world: int,
    vocab: int,
    block: int,
    *,
    fp32: bool = False,
    pallas_logits: bool = True,
):
    """Greedy DSpark draft picks on the vocab-parallel head, without the [T, V]
    logits: (rows [W*T, D] bf16, head [V, D] bf16, markov_w1 W copies
    [W*V, r] bf16, markov_w2 [V, r] bf16, anchors [W*R] i32, ranks [W] i32),
    all sharded on axis 0, T = R * block -> tokens [W*R, block] i32.

    Each rank scores every rank's rows on its vocab slice. A pick adds
    bf16(markov_w1[prev] @ markov_w2_slice^T) to the slice's logits, rounds the
    sum to BF16, takes the slice's (max, first index), and the ranks exchange
    one (value, index) pair per request. Slices are in rank order, so the
    lowest rank winning a tie gives the first-index argmax over the whole
    vocab, as the full-vocab pick does.
    """
    (axis,) = mesh.axis_names
    shard = vocab // world

    def local(x, w, w1, w2, anchors, ranks):
        rows, width = x.shape
        requests = rows // block
        # Slot-major rows [block, R]: pick i reads one contiguous [W*R, V/W]
        # block of the logits instead of a strided row every block rows.
        x = x.reshape(requests, block, width).transpose(1, 0, 2).reshape(rows, width)
        copies = jnp.broadcast_to(x[None], (world, rows, width))
        every = jax.lax.all_to_all(
            copies.reshape(world * rows, width), axis, 0, 0, tiled=True
        )
        # Match epic's whole-head slot sampler only where it actually ran:
        # the Pallas head always emitted BF16; otherwise FP32 logits fell
        # through to the ordinary Markov loop.
        fused = (requests, block, vocab, width, w1.shape[1]) == (
            48,
            5,
            129280,
            5120,
            256,
        ) and (pallas_logits or not fp32)
        part = _dot(every, w)
        if fused or not fp32:
            part = _bf16(part).astype(jnp.bfloat16)
        part = part.reshape(world, block, requests, shard)
        # The rank arrives as a per-device input: axis_index lowers to
        # partition-id, which the torch_tpu export path refuses.
        rank = ranks[0]
        prev = jax.lax.all_to_all(
            jnp.broadcast_to(anchors[None], (world, requests)),
            axis,
            0,
            0,
            tiled=True,
        ).reshape(world * requests)
        tokens = []
        for i in range(block):
            bias = _dot(w1[prev], w2)
            if not fused and not fp32:
                bias = _bf16(bias)
            scores = (
                part[:, i].reshape(world * requests, shard).astype(jnp.float32) + bias
            )
            if fused or not fp32:
                scores = _bf16(scores)
            first = jnp.argmax(scores, axis=-1).astype(jnp.int32)
            value = jnp.take_along_axis(scores, first[:, None], axis=1)[:, 0]
            # [2, W*R] i32 per rank -> [W, 2, W*R]: every rank's slice winner.
            packed = jnp.stack(
                [jax.lax.bitcast_convert_type(value, jnp.int32), first + rank * shard]
            )
            got = jax.lax.all_to_all(
                jnp.broadcast_to(packed[None], (world,) + packed.shape),
                axis,
                0,
                0,
                tiled=True,
            )
            winner = jnp.argmax(
                jax.lax.bitcast_convert_type(got[:, 0], jnp.float32), axis=0
            )
            prev = jnp.take_along_axis(got[:, 1], winner[None], axis=0)[0]
            tokens.append(prev)
        every_tokens = jnp.stack(tokens, axis=1)
        return jax.lax.dynamic_slice_in_dim(
            every_tokens, rank * requests, requests, axis=0
        )

    def picks(
        x: jax.Array,
        w: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        anchors: jax.Array,
        ranks: jax.Array,
    ) -> jax.Array:
        rows = P(axis, None)
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(rows, rows, rows, rows, P(axis), P(axis)),
            out_specs=rows,
            check_vma=False,
        )(x, w, w1, w2, anchors, ranks)

    return picks
