# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram tables in HBM, looked up on device across the node-local DP group.

With ``TPU_DEEPSEEK_V41_ENGRAM_HBM=first`` (only the first Engram layer, which
only layer 0 can hide; later layers keep the host path, overlapped with the
layers before them; the default ``auto`` selects it on EP groups of >= 16
ranks) or ``all``, each DP rank uploads its head shard of the node-local
Engram table (``ParallelEngramEmbedding.node_head_shard``: the rows a
head-sharded host table already holds, or the same rows of a DP-shared one)
into HBM once, and every step's lookup becomes one SPMD op over the EP mesh:

1. all-gather of the node's n-gram hashes (``axis_index_groups`` = node),
2. each rank gathers its heads' FP8 bytes / E8M0 scale bytes for every token
   of its node,
3. all-to-all back, so each rank holds every head of its own tokens in head
   shard order, dequantized to bf16 -- the rows ``Engram._ready_rows`` returns.

The host path's D2H of the hashes, its two gloo collectives (hash all-gather,
row all-to-all; none for a DP-shared table), the host gather and the H2D
upload all leave the step; the device lookup costs ~0.1 ms per Engram layer at
288 decode tokens per rank. The tables take HBM away from the KV cache
(~11.8 GiB per DeepSeek-V4.1-Flash Engram layer per rank with an 8-rank node).
"""

import os
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v41 import (
    engram_exchanged_rows,
    engram_lookup_rows,
)
from vllm_torchtpu.logger import init_logger

from .engram import _INVALID_SCALE

logger = init_logger(__name__)

# Single character: torch_tpu's local-shape helper iterates a spec entry.
_AXIS = "d"
_ENV = "TPU_DEEPSEEK_V41_ENGRAM_HBM"
# ``auto`` enables ``first`` from this EP size: measured faster at EP16; at EP8
# the 11.8 GiB table costs ~37% of the KV pool.
AUTO_MIN_EP_SIZE = 16
# Token buckets up to this size exchange rows and scales in one all-to-all.
MERGED_EXCHANGE_MAX_TOKENS = 64
# Token buckets up to this size read their rows by DMA (engram_lookup_rows):
# its time grows with the valid rows (~40 ns a valid row on tpu7x: two
# copies of ~14 ns plus the loops), XLA's with all of them (~20-30 ns a row),
# and buckets past 16 tokens hold mostly valid rows.
DECODE_KERNEL_MAX_TOKENS = 16
# Hash of a padding token (``Engram._hbm_lookup``): never a table row.
PADDING_HASH = -1


def _tp_size() -> int:
    from vllm.distributed import get_tensor_model_parallel_world_size

    try:
        return int(get_tensor_model_parallel_world_size())
    except AssertionError:  # parallel state not initialised (unit tests)
        return 1


def should_use_hbm_lookup(
    *,
    staged_raw: torch.Tensor | None,
    dp_size: int,
    layer_hash_index: int,
    dp_shared: bool = False,
) -> bool:
    """Whether an Engram layer should serve its rows from HBM.

    Engram layers call this once and cache the answer. ``auto`` acts as
    ``first`` on EP groups of at least ``AUTO_MIN_EP_SIZE`` ranks with
    head-sharded host tables and as ``off`` otherwise (``dp_shared`` tables
    need an explicit mode). An explicitly set mode that cannot apply raises;
    the default falls back to the host path with a warning naming the reason.
    """
    mode = envs.TPU_DEEPSEEK_V41_ENGRAM_HBM.lower()
    explicit = _ENV in os.environ and mode != "auto"
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    group = get_ep_group()
    if mode == "auto":
        ep_size = int(group.world_size) if group is not None else 1
        if ep_size < AUTO_MIN_EP_SIZE or dp_shared:
            return False
        mode = "first"
    if mode == "off" or (mode == "first" and layer_hash_index != 0):
        return False

    if staged_raw is None or staged_raw.device.type != "tpu":
        reason = "Engram CPU offload with TPU staging is not active"
    elif dp_size <= 1:
        reason = "there is no node-local Engram DP group to shard the table over"
    elif _tp_size() != 1:
        # The lookup groups blocks of dp_size consecutive EP mesh indices as
        # one node; that layout is only established for TP1 (DP == EP).
        reason = "tensor parallelism is > 1"
    elif group is None:
        reason = "there is no expert-parallel group"
    else:
        return True
    if explicit:
        raise ValueError(f"{_ENV}={mode} cannot apply: {reason}; set it to 'off'")
    logger.warning_once(
        "[DSV41] %s=auto selected %s but %s; using the host lookup",
        _ENV,
        mode,
        reason,
    )
    return False


def gather_shard_meta(
    head_start: int, vocab_start: int, vocab_end: int, rows: int
) -> tuple[tuple[int, int, int, int], ...]:
    """(head_start, vocab_start, vocab_end, rows) of every EP rank, rank-ordered."""
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    group = get_ep_group()
    if group is None:
        raise RuntimeError("Engram HBM lookup needs an expert-parallel group")
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(
        gathered,
        (int(group.rank_in_group), head_start, vocab_start, vocab_end, rows),
        group=group.cpu_group,
    )
    return tuple(tuple(g[1:]) for g in sorted(gathered))


def padded_rows(rows: int) -> tuple[int, int]:
    """Rows per rank of the HBM table and of its scale table: as many as the
    decode lookup's copies need (``engram_lookup_rows``: whole 32-bit words of
    the table, whole 128-row tiles of the scales), and no more: a table padded
    to 32-row multiples takes another tiling, on which the XLA row gathers of
    the other buckets run slower."""

    def up(n: int, align: int) -> int:
        return -(-n // align) * align

    return (
        up(rows, engram_lookup_rows.TABLE_ROW_ALIGN),
        up(rows, engram_lookup_rows.SCALE_ROW_ALIGN),
    )


def upload_table(
    weight: torch.Tensor, scales: torch.Tensor, device: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy this rank's host head shard to HBM, padded to ``rows`` rows and
    further as ``padded_rows`` says.

    Every rank's shard must have one shape for the SPMD lookup; padded rows
    carry the invalid scale. Raw bytes cross in bounded chunks.
    """
    src = weight.view(torch.uint8)
    n, dim = src.shape
    table_rows, scale_rows = padded_rows(rows)
    table = torch.zeros((table_rows, dim), dtype=torch.uint8, device=device)
    table_scales = torch.full(
        (scale_rows, scales.shape[1]),
        _INVALID_SCALE,
        dtype=torch.uint8,
        device=device,
    )
    table_scales[:n].copy_(scales.to(device))
    step = max(1, (256 << 20) // dim)
    for start in range(0, n, step):
        end = min(start + step, n)
        table[start:end].copy_(src[start:end].to(device))
    return table, table_scales


def dequant(raw: jax.Array, scale: jax.Array, block_size: int) -> jax.Array:
    """JAX twin of ``engram.dequant_fp8_rows``, bit for bit."""
    values = jax.lax.bitcast_convert_type(raw, jnp.float8_e4m3fn).astype(jnp.float32)
    power = jax.lax.bitcast_convert_type(scale.astype(jnp.int32) << 23, jnp.float32)
    power = jnp.repeat(power, block_size, axis=-1)
    invalid = jnp.repeat(scale == _INVALID_SCALE, block_size, axis=-1)
    return jnp.where(invalid, 0.0, values * power).astype(jnp.bfloat16)


def make_lookup(
    mesh,
    n_cols: int,
    part_cols: int,
    rows: int,
    dim: int,
    block_size: int,
    node_size: int,
    meta: tuple[tuple[int, int, int, int], ...],
    after: bool = False,
):
    """The SPMD lookup over ``mesh``: (hashes [W*T, C] i32, tables
    [W*rows, dim] u8, scales [W*rows, B] u8, ranks [W, 1] i32), all sharded on
    axis 0, -> bf16 rows [W*T, part_cols * node_size * dim]: each token's
    heads side by side, the layout the K/V projection takes (a 3-D output tiles
    its last two dims, so XLA would relayout it before the projection).

    The token count ``T`` comes from the hashes' shape, so one lookup serves
    every token bucket and can be traced into each bucket's compiled graph.

    With ``after``, the lookup takes one more array, ``dep`` [W*T, ...] sharded
    on axis 0, and returns ``(rows, dep)``: the exchanged bytes are dequantized
    only once ``dep`` exists. Started early, the bandwidth-bound row exchange
    of a prefill bucket is then not waited for before ``dep``'s producers."""
    world = len(meta)
    if world % node_size:
        raise ValueError(f"EP size {world} is not a multiple of node size {node_size}")
    blocks = dim // block_size
    cols = part_cols * node_size
    head_start = jnp.asarray(np.array([m[0] for m in meta], np.int32))
    vocab_start = jnp.asarray(np.array([m[1] for m in meta], np.int32))
    vocab_end = jnp.asarray(np.array([m[2] for m in meta], np.int32))
    groups = (
        [list(range(g, g + node_size)) for g in range(0, world, node_size)]
        if world > node_size
        else None
    )

    # Read once here: the env must not change a graph traced later.
    use_rows_kernel = envs.TPU_DEEPSEEK_V41_ENGRAM_HBM_ROWS_KERNEL
    use_decode_kernel = envs.TPU_DEEPSEEK_V41_ENGRAM_HBM_DECODE_KERNEL

    def local(h, table, scales, rank, *dep):
        # A rank operand rather than lax.axis_index, which lowers to
        # partition-id and is rejected on this SPMD path.
        me = rank[0, 0]
        num_tokens = h.shape[0]
        # The node's hashes, [node, T, C], as an all-to-all of node_size copies
        # rather than an all-gather. Serving sets
        # --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0 (the
        # topology MoE preprocess needs it), which offloads this all-gather to
        # SparseCore; with that offload EP16 decode degenerates on multi-rank
        # replays, and the all-to-all form does not.
        # TODO(wenqin): find out why the SparseCore-offloaded all-gather breaks
        # decode here. This all-to-all should not be needed: check whether the
        # diagnosis is wrong or XLA's SparseCore all-gather offload has a bug.
        copies = jnp.broadcast_to(h[None], (node_size, *h.shape))
        hashes = jax.lax.all_to_all(
            copies.reshape(node_size * num_tokens, h.shape[1]),
            _AXIS,
            0,
            0,
            tiled=True,
            axis_index_groups=groups,
        ).reshape(node_size, num_tokens, h.shape[1])
        merged = num_tokens <= MERGED_EXCHANGE_MAX_TOKENS
        rows_kernel = (
            not merged
            and use_rows_kernel
            and jax.default_backend() == "tpu"
            and engram_exchanged_rows.supports(dim, block_size, num_tokens)
        )
        decode_kernel = (
            merged
            and num_tokens <= DECODE_KERNEL_MAX_TOKENS
            and use_decode_kernel
            and jax.default_backend() == "tpu"
            and engram_lookup_rows.supports(
                table.shape[0],
                scales.shape[0],
                dim,
                blocks,
                n_cols,
                node_size * num_tokens * part_cols,
            )
        )
        if decode_kernel:
            # The scale table is stored [rows, blocks] minor-first: its
            # transpose is the same bytes, the row-major form the kernel reads.
            rows_with_scales = engram_lookup_rows.lookup_rows(
                table,
                scales.T,
                hashes,
                jnp.stack([head_start, vocab_start, vocab_end]),
                rank.reshape(1),
                heads=part_cols,
            )
        else:
            heads = head_start[me] + jnp.arange(part_cols, dtype=jnp.int32)
            # Indices are clipped into range already; "clip" is XLA's native
            # gather, where the default "fill" adds an out-of-bounds select
            # over the rows.
            ids = jnp.take(hashes, jnp.clip(heads, 0, n_cols - 1), axis=2, mode="clip")
            valid = (
                (heads < n_cols)[None, None, :]
                & (ids >= vocab_start[me])
                & (ids < vocab_end[me])
            )
            if not merged:
                # Head-major [source rank, heads, T]: the gathered rows reshape
                # to the exchange's operand for free, with no 3-head tile
                # padding.
                ids, valid = jnp.swapaxes(ids, 1, 2), jnp.swapaxes(valid, 1, 2)
            # Ids with no row here (padding tokens, dead n-grams) read distinct
            # rows, dropped below by their invalid scale: lockstep pads decode
            # ranks to a prefill chunk's bucket, and gathering one row for all
            # of those padding tokens serializes the gather on it (~6x slower
            # at 24,576 rows).
            distinct = jnp.arange(ids.size, dtype=jnp.int32).reshape(ids.shape) % rows
            row = jnp.where(valid, ids - vocab_start[me], distinct).reshape(-1)
            raw = jnp.take(table, row, axis=0, mode="clip").reshape(*ids.shape, dim)
            scale = jnp.take(scales, row, axis=0, mode="clip")
            scale = scale.reshape(*ids.shape, blocks)
            scale = jnp.where(valid[..., None], scale, jnp.uint8(_INVALID_SCALE))
            if merged:
                rows_with_scales = jnp.concatenate([raw, scale], axis=-1)

        def exchange_only(x):
            return jax.lax.all_to_all(
                x, _AXIS, 0, 0, tiled=True, axis_index_groups=groups
            )

        def held(*xs):
            # Both barrier outputs are used, so the ordering holds.
            nonlocal dep
            if not dep:
                return xs
            *xs, d = jax.lax.optimization_barrier((*xs, *dep))
            dep = (d,)
            return xs

        def result(rows):
            return (rows, *dep) if dep else rows

        def exchange(x):
            # [source rank, T, heads, ...] (or head-major [source rank, heads,
            # T, ...]) -> [T, source rank * heads, ...]: the head shard order
            # of the host exchange.
            order = (1, 0, 2, 3) if merged else (2, 0, 1, 3)
            return jnp.transpose(exchange_only(x), order).reshape(num_tokens, cols, -1)

        if merged:
            # Latency-bound: one all-to-all of rows with their scales appended
            # instead of two.
            (rows_with_scales,) = held(exchange(rows_with_scales))
            raw, scale = rows_with_scales[..., :dim], rows_with_scales[..., dim:]
        elif rows_kernel:
            # Bandwidth-bound: rows and scales go apart (as below). The kernel
            # writes the head-major exchange's rows token-major in one pass.
            raw, scale = held(exchange_only(raw), exchange_only(scale))
            return result(
                engram_exchanged_rows.exchanged_rows(raw, scale, block=block_size)
            )
        else:
            # Bandwidth-bound: appending the dim // block_size scale bytes pads
            # every dim-byte row to the next 128-byte tile, so they go alone.
            raw, scale = held(exchange(raw), exchange(scale))
        return result(dequant(raw, scale, block_size).reshape(num_tokens, cols * dim))

    rows_spec = P(_AXIS, None)

    def lookup(h: jax.Array, w: jax.Array, s: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(rows_spec,) * 4,
            out_specs=rows_spec,
            check_vma=False,
        )(h, w, s, rank)

    def lookup_after(
        h: jax.Array, w: jax.Array, s: jax.Array, rank: jax.Array, dep: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(rows_spec,) * 5,
            out_specs=(rows_spec, rows_spec),
            check_vma=False,
        )(h, w, s, rank, dep)

    return lookup_after if after else lookup


# One entry per layer, shared by every token bucket; never evict, or a rebuilt
# op would re-register the same op name while serving.
@cache
def build_lookup_op(
    layer: int,
    n_cols: int,
    part_cols: int,
    rows: int,
    dim: int,
    block_size: int,
    node_size: int,
    meta: tuple[tuple[int, int, int, int], ...],
    after: bool = False,
):
    """Torch op for ``make_lookup`` over the EP mesh, one per layer (and one
    more per layer for its ``after`` form, ``(hashes, ..., dep) -> (rows,
    dep)``, dep [T, ...] 2-D).

    The op is called inside the compiled encoder graph (``Engram._ready_rows``),
    so its fake derives the output from the (possibly symbolic) token dim."""
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

    mesh = build_ep_mesh(axis_name=_AXIS)
    if mesh is None:
        raise RuntimeError("Engram HBM lookup needs an expert-parallel mesh")
    lookup = make_lookup(
        mesh, n_cols, part_cols, rows, dim, block_size, node_size, meta, after
    )
    cols = part_cols * node_size
    op = jax_op(
        f"pallas::dsv41_engram_hbm_l{layer}" + ("_after" if after else ""),
        lookup,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None),) * (5 if after else 4),
        output_partition_specs=(P(_AXIS, None),) * 2 if after else P(_AXIS, None),
    )

    def fake(h, w, s, rank, *dep):
        rows = h.new_empty((h.shape[0], cols * dim), dtype=torch.bfloat16)
        return (rows, torch.empty_like(dep[0])) if dep else rows

    op.register_fake(fake)
    logger.info(
        "[DSV41] Engram HBM lookup: layer=%d heads=%d rows/rank=%d",
        layer,
        cols,
        rows,
    )
    return op
