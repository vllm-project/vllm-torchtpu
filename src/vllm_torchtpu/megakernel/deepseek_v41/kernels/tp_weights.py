# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-TP MoE weights built on the devices from the stock EP GMM arrays.

The stock model at TP 8 + EP 8 keeps, on the device of TP rank ``t``, the 48
whole experts ``48 t .. 48 t + 47`` in its GMM form: ``w13`` u8 ``[48, H / 2,
2 I]`` (byte ``k`` = contraction rows ``2 k`` (low nibble) and ``2 k + 1``,
gate columns then up columns), ``w2`` u8 ``[48, I / 2, H]`` and the 4-D FP32
block scales ``[48, blocks, 1, N]``. The expert-TP layout splits each expert
over ``split`` ranks: kernel rank ``r`` needs its own intermediate slice of
the experts of its group (:func:`experts.pack_tp`). Per layer, each rank cuts
every slice of its 48 experts and packs it (four GMM byte rows are one
``pack_fp4`` word of eight rows), one all-to-all inside the group delivers the
slices, and the received experts are ordered by expert id. One layer at a
time: a layer's stock arrays can be released before the next layer's build.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed
from vllm_torchtpu.megakernel.deepseek_v41.kernels import moe

U32 = jnp.uint32
LANES = 128


def _words(rows):
    """u8 GMM rows ``[..., 4 n, c]`` -> u32 ``[..., n, c]``: byte ``b`` of word
    ``r`` is row ``4 r + b``."""
    *lead, k, c = rows.shape
    parts = rows.reshape(*lead, k // 4, 4, c).astype(U32)
    return functools.reduce(
        jnp.bitwise_or, [parts[..., b, :] << (8 * b) for b in range(4)]
    )


def _columns(x, columns):
    """``x[..., columns]`` for a static ascending-run index list, as slices."""
    runs, start = [], 0
    for i in range(1, len(columns) + 1):
        if i == len(columns) or columns[i] != columns[i - 1] + 1:
            runs.append(x[..., columns[start] : columns[i - 1] + 1])
            start = i
    return jnp.concatenate(runs, axis=-1)


def _slices(spec: moe.MoESpec, w13, s13, w2, s2):
    """One rank's stock experts -> the blobs of every position of its group:
    ``[split, local, blob_rows, blob_lanes]`` u32."""
    es = spec.expert_spec
    local = w13.shape[0]
    lanes, blocks, tiles = es.blob_lanes, es.gate_up_blocks, es.blob_lanes // LANES
    k = es.width // routed.PACK

    def zeros(rows, n=lanes):
        return jnp.zeros((local, rows, n), U32)

    out = []
    for position in range(es.split):
        columns = routed.tp_columns(es, position).tolist()
        words = _words(_columns(w13, columns))
        scales = lax.bitcast_convert_type(_columns(s13[:, :, 0, :], columns), U32)
        parts: list[Any] = [words[:, :, :lanes]]
        tail_scales = []
        if es.tail_lanes:
            parts.append(routed.fold_tail(es, words[:, :, lanes:]))
            for first in range(0, blocks, tiles):
                row = [
                    jnp.concatenate(
                        [scales[:, b : b + 1, lanes:], zeros(1, LANES - es.tail_lanes)],
                        axis=2,
                    )
                    if b < blocks
                    else zeros(1, LANES)
                    for b in range(first, first + tiles)
                ]
                tail_scales.append(jnp.concatenate(row, axis=2))
        parts += [scales[:, :, :lanes], *tail_scales]
        used = sum(p.shape[1] for p in parts)
        parts.append(zeros(es.down_at - used))
        lo = position * es.width
        rows = _words(w2[:, lo // 2 : (lo + es.width) // 2])
        first, last = lo // routed.BLOCK, (lo + es.width - 1) // routed.BLOCK
        segments = lax.bitcast_convert_type(s2[:, [first, last], 0, :], U32)
        for c in range(es.hidden // lanes):
            group = slice(c * lanes, (c + 1) * lanes)
            parts += [
                rows[:, :, group],
                segments[:, :, group],
                zeros(es.down_group_rows - k - 2),
            ]
        out.append(jnp.concatenate(parts, axis=1))
    return jnp.stack(out)


def layer_fn(mesh, spec: moe.MoESpec, axis: str):
    """Jitted: one layer's stock GMM arrays -> its expert-TP blobs ``x_w``
    ``[ranks, local_experts, blob_rows, blob_lanes]`` u32, sharded over ``axis``
    on the leading kernel-rank axis.

    The stock arrays carry a leading kernel-rank axis sharded over ``axis``:
    ``w13`` u8 ``[ranks, local, H / 2, 2 I]``, ``w13_scale`` FP32 ``[ranks,
    local, H / 512, 1, 2 I]``, ``w2`` u8 ``[ranks, local, I / 2, H]``,
    ``w2_scale`` FP32 ``[ranks, local, I / 512, 1, H]``; kernel rank ``r`` holds
    stock shard ``spec.shard(r)``.
    """
    if spec.layout != "tp":
        raise ValueError("expert-TP weights need an expert-TP spec")
    rank_of = {spec.shard(r): r for r in range(spec.ranks)}
    # Each group's kernel ranks by position (shard ``split * g + position``).
    groups = [
        [rank_of[g + p] for p in range(spec.split)]
        for g in range(0, spec.ranks, spec.split)
    ]

    def local(w13, s13, w2, s2):
        blobs = _slices(spec, w13[0], s13[0], w2[0], s2[0])
        blobs = lax.all_to_all(blobs, axis, 0, 0, axis_index_groups=groups, tiled=True)
        # The slices of the group's shards in order: experts by id.
        return blobs.reshape(1, -1, *blobs.shape[2:])

    sharded = P(axis)
    fn = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(sharded,) * 4,
        out_specs=sharded,
        check_vma=False,
    )
    return jax.jit(fn)
