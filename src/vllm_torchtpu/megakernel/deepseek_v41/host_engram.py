# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stack's Engram tables in pinned host memory, built from the stock's.

The stock keeps each rank's Engram shard on the host (``engram.embed_tokens``
``weight`` [rows, 256] FP8 bytes and ``weight_scale_inv`` [rows, 8] E8M0
bytes, CPU tensors). The stack reads its own packing
(``engram.HostTableSpec``: 15 packed rows per 4 KiB tile, both layers in one
int32 ``[tiles, 1024]`` array) from pinned host memory with in-kernel DMAs.
torch_tpu holds a pinned-host tensor as the output of ``torch.ops.ao.offload``
of a device tensor, and its writes only happen on the device: the table is
packed on the host in chunks of tiles, staged into a device tensor by one
donated op, then offloaded (the staging tensor is freed). The jax_op
placeholders give a pinned-host tensor its memory kind (``bridge``), so the
stack's ``pl.HOST`` operand reads it in place on every call.
"""

from __future__ import annotations

import concurrent.futures
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel import bridge
from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram

TILE_ROWS = engram.HOST_TILE_LINES  # logical rows of an 8-tile row block
CHUNK_TILES = 1 << 16  # tiles packed and staged per call (256 MiB)
PACK_THREADS = 4  # host threads packing chunks (numpy releases the GIL)


def logical_rows(tiles: np.ndarray) -> np.ndarray:
    """Tiles ``[8 m, 1024]`` (each tile's words in order) -> the logical
    ``[8 m, 1024]`` rows whose (8, 128)-tiled layout stores them in that
    order: tile ``8 b + c`` is rows ``8 b ..`` and lanes ``128 c ..``."""
    blocks = tiles.reshape(-1, TILE_ROWS, TILE_ROWS, 128)
    return np.ascontiguousarray(blocks.transpose(0, 2, 1, 3)).reshape(tiles.shape)


def tile_range(
    spec: engram.HostTableSpec,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    first: int,
    count: int,
) -> np.ndarray:
    """Tiles ``first .. first + count - 1`` of the table ([count, 1024]
    int32): each layer's rows ``(raw, scales)`` packed 15 to a tile from the
    layer's base tile; tiles past a layer's rows are zero."""
    out = np.zeros((count, engram.HOST_TILE_WORDS), np.int32)
    per = engram.HOST_ROWS_PER_TILE
    for layer, (raw, scales) in enumerate(layers):
        base = spec.bases[layer]
        lo, hi = max(first, base), min(first + count, base + spec.layer_tiles[layer])
        if lo >= hi:
            continue
        rows = slice((lo - base) * per, min((hi - base) * per, raw.shape[0]))
        if rows.start >= rows.stop:
            continue
        words = engram._row_words(raw[rows], scales[rows])
        tiles = engram.tiles_of_words(words)
        out[lo - first : lo - first + tiles.shape[0]] = tiles
    return out


def _stage_op(mesh, axis: str, shape: tuple[int, int], chunk: int):
    def write(table, rows, start):
        return (lax.dynamic_update_slice(table, rows[0], (start[0, 0], 0)),)

    return bridge.register_op(
        f"pallas::dsv41_engram_stage_{shape[0]}x{chunk}",
        mesh,
        write,
        (P(axis), P(axis), P(axis)),
        (P(axis),),
        donate_argnums=(0,),
    )


def _zeros_op(mesh, axis: str, shape: tuple[int, int]):
    return bridge.register_op(
        f"pallas::dsv41_engram_zeros_{shape[0]}",
        mesh,
        lambda anchor: (jnp.zeros(shape, jnp.int32),),
        (P(axis),),
        (P(axis),),
    )


def build(
    mesh,
    axis: str,
    spec: engram.HostTableSpec,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    chunk_tiles: int = CHUNK_TILES,
) -> torch.Tensor:
    """This worker's table ``[tiles, 1024]`` int32 in pinned host memory from
    its stock shard of each Engram layer (``raw`` [rows, 256] uint8,
    ``scales`` [rows, 8] uint8)."""
    import torch._functorch._activation_offloading.offload_ops  # noqa: F401

    if chunk_tiles % TILE_ROWS:
        raise ValueError("chunks of whole 8-tile row blocks")
    shape = spec.shape
    chunk = min(chunk_tiles, shape[0])
    stage = _stage_op(mesh, axis, shape, chunk)
    anchor = torch.zeros((1, 1), dtype=torch.int32, device="tpu")
    (table,) = _zeros_op(mesh, axis, shape)(anchor)
    # The last chunk ends at the table's end (overlapping its predecessor).
    firsts = [min(f, shape[0] - chunk) for f in range(0, shape[0], chunk)]

    def pack(first):
        return first, logical_rows(tile_range(spec, layers, first, chunk))

    with concurrent.futures.ThreadPoolExecutor(PACK_THREADS) as pool:
        pending = [pool.submit(pack, f) for f in firsts[: 2 * PACK_THREADS]]
        for i in range(len(firsts)):
            first, rows = pending.pop(0).result()
            if i + len(pending) + 1 < len(firsts):
                pending.append(pool.submit(pack, firsts[i + len(pending) + 1]))
            start = np.full((1,), first, np.int32)
            (table,) = stage(table, bridge.upload(rows), bridge.upload(start))
    # No element reads of the device table (torch_tpu would copy it whole);
    # reading the pinned table's first tile runs the staging and the offload,
    # so the device staging is freed before the next allocations.
    want = logical_rows(tile_range(spec, layers, 0, TILE_ROWS))[:, :128]
    (staged,) = _peek_op(mesh, axis, shape)(table)
    staged = staged[0].cpu().numpy()
    pinned = torch.ops.ao.offload(table)
    del table
    (first,) = _first_tile_op(mesh, axis, shape)(pinned)
    first = first[0].cpu().numpy()
    if not np.array_equal(first, want):
        raise RuntimeError(
            "the pinned Engram table does not hold the packed tiles: staged "
            f"{np.array_equal(staged, want)} {staged[0, :4].tolist()}, pinned "
            f"{first[0, :4].tolist()} {first[1, :4].tolist()}, want "
            f"{want[0, :4].tolist()} {want[1, :4].tolist()}"
        )
    return pinned


def _peek_op(mesh, axis: str, shape: tuple[int, int]):
    """The device table's first (8, 128) words (a small slice op)."""
    return bridge.register_op(
        f"pallas::dsv41_engram_peek_{shape[0]}",
        mesh,
        lambda table: (table[:8, :128][None],),
        (P(axis),),
        (P(axis),),
    )


def _first_tile_op(mesh, axis: str, shape: tuple[int, int]):
    """The pinned table's first (8, 128) words, read by a host DMA."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def read(table):
        def kernel(table_ref, out_ref, stage_ref, buf, sem):
            c = pltpu.make_async_copy(
                table_ref.at[pl.ds(0, 8), pl.ds(0, 128)], stage_ref, sem.at[0]
            )
            c.start()
            c.wait()
            d = pltpu.make_async_copy(stage_ref, buf, sem.at[1])
            d.start()
            d.wait()
            out_ref[...] = buf[...]

        out, _ = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((8, 128), jnp.int32),
                jax.ShapeDtypeStruct((8, 128), jnp.int32),
            ),
            in_specs=[pl.BlockSpec(memory_space=pl.HOST)],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pl.ANY),
            ),
            scratch_shapes=[
                pltpu.VMEM((8, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        )(table)
        return (out[None],)

    return bridge.register_op(
        f"pallas::dsv41_engram_first_tile_{shape[0]}",
        mesh,
        read,
        (P(axis),),
        (P(axis),),
    )


def stock_layers(
    weights, layer_ids: Sequence[int]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The worker's stock host shards ``(raw, scales)`` (uint8 views, no copy)."""
    out = []
    for layer in layer_ids:
        arrays = weights.layers[layer]
        raw = arrays["engram.embed_tokens.weight"]
        scales = arrays["engram.embed_tokens.weight_scale_inv"]
        if raw.device.type != "cpu" or scales.device.type != "cpu":
            raise NotImplementedError(
                "the stack's host Engram tables are built from the stock's host "
                "shards: set --engram-config '{\"cpu_offload\": true}'"
            )
        out.append((raw.view(torch.uint8).numpy(), scales.view(torch.uint8).numpy()))
    return out


def check(table: torch.Tensor, spec: engram.HostTableSpec) -> None:
    if tuple(table.shape) != spec.shape or table.dtype != torch.int32:
        raise ValueError(f"host table {tuple(table.shape)} is not {spec.shape} int32")
    if not bridge.is_pinned_host_tensor(table):
        raise RuntimeError("the Engram table is not in pinned host memory")
