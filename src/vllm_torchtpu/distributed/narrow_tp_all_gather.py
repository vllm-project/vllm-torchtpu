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
"""Arms the TP group's narrow all-gathers on Pallas `axis_all_gather`.

Narrow blocks move in one round of point-to-point remote DMAs via
`kernels/collectives/axis_all_gather.py` with a distinct `COLLECTIVE_ID` (26)
so its barrier semaphore stays isolated from other collective kernels.

A narrow all-gather moves a few rows of at most `MAX_ROW_BYTES` per rank, such
as a column-parallel layer's output (`bf16 [64, 256]`) or a vocab-parallel
argmax's (value, index) pairs (`f32 [64, 2]`). Gated behind
`TPU_PALLAS_NARROW_TP_AG` (default False), armed once per process with every
rank agreeing on the EP mesh (which must equal the TP group in rank order). One
torch op serves every token bucket: inside the exported JAX function, blocks
of at most `MAX_BLOCK_BYTES` aligned to 512 bytes move as a `uint16 [2, n]` tile
(2- and 4-byte dtypes bit-cast losslessly to `uint16`, avoiding XLA:TPU `bf16`
subnormal flush-to-zero on `int32`/`float32` bit patterns); all other blocks
fall back to `jax.lax.all_gather`.
"""

import faulthandler
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::narrow_tp_all_gather"
# Distinct from axis_all_gather (9) and other remote-DMA collective ids.
COLLECTIVE_ID = 26
# A row as wide as a TP32-sharded 8192-column bf16 activation; wider rows (the
# sequence-parallel activations) keep XLA's all-gather and its SparseCore
# offload.
MAX_ROW_BYTES = 512
# Blocks up to 32 KiB per rank (e.g. bf16 [64, 256], f32 [64, 2]).
MAX_BLOCK_BYTES = 2 * 8192 * 2
_DTYPES = (torch.bfloat16, torch.float32, torch.int32)
# A wrong mesh or rank order hangs the kernel's barrier: dump stacks and exit.
SELFTEST_TIMEOUT_S = 300
# (rows, columns, dtype): narrow bf16, f32, and int32 blocks (rows=64 and
# rows=128) routed to axis_all_gather, and one block too small for the
# 512-byte tile (XLA's all-gather fallback).
_SELFTEST_CASES = (
    (64, 256, torch.bfloat16),
    (64, 2, torch.float32),
    (128, 2, torch.float32),
    (64, 2, torch.int32),
    (128, 2, torch.int32),
    (8, 2, torch.float32),
)


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    rank: torch.Tensor  # this rank's mesh index, int32 [1]


_ARMED: _Armed | None = None
# Arming runs at most once per engine.
_DONE = False
# Built ops by mesh device ids: ops registered under one name share a dispatch
# entry, so a later engine on the same mesh reuses its op.
_OPS: dict[tuple[int, ...], Any] = {}


def staged_tile(num_bytes: int) -> tuple[int, int] | None:
    """The uint16 [2, n] tile `axis_all_gather` moves a block of `num_bytes` in,
    or None for a block it does not take: n a whole number of 128 lanes (so
    `num_bytes` is a positive multiple of 512 B) and at most `MAX_BLOCK_BYTES`.
    """
    if not 0 < num_bytes <= MAX_BLOCK_BYTES or num_bytes % (2 * 2 * 128):
        return None
    return 2, num_bytes // 4


def gather_local(
    axis: str,
    *,
    collective_id: int = COLLECTIVE_ID,
    interpret: bool = False,
):
    """Per-rank body of the op, for `jax.shard_map` over `axis`:
    `(x [r, h], rank int32 [1]) -> [n, r, h]` in mesh order."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    from vllm_torchtpu.kernels.collectives import axis_all_gather

    def local(x: jax.Array, rank: jax.Array) -> jax.Array:
        tile = staged_tile(x.size * x.dtype.itemsize)
        if tile is None:
            return lax.all_gather(x, axis)
        block = x.reshape(-1)
        if x.dtype != jnp.uint16:
            # Stage raw bits as uint16 (never bfloat16): XLA:TPU flushes bf16
            # subnormals (0x0001..0x007F, 0x8001..0x807F) to zero during
            # linear<->tiled packing, corrupting int32 token IDs (1..127 and
            # >=65536) and float32 special/subnormal bit patterns.
            block = lax.bitcast_convert_type(block, jnp.uint16)
        out = axis_all_gather.all_gather(
            [block.reshape(tile)],
            rank,
            axis,
            axes=(0,),
            tiled=(False,),
            collective_id=collective_id,
            interpret=interpret,
        )[0]
        words = jnp.dtype(x.dtype).itemsize // 2
        if words > 1:
            out = out.reshape(out.shape[0], -1, words)
        if x.dtype != jnp.uint16:
            out = lax.bitcast_convert_type(out, x.dtype)
        return out.reshape(out.shape[0], *x.shape)

    return local


def _build_op(mesh: Any, axis: str) -> Any:
    ids = tuple(int(d.id) for d in mesh.devices.flat)
    if ids in _OPS:
        return _OPS[ids]
    if _OPS:
        raise RuntimeError(
            f"{OP_NAME} is registered for devices {next(iter(_OPS))}, not {ids}"
        )
    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    local = gather_local(axis)
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    # vLLM traces with a dynamic token dimension: [rows, h] -> [n, rows, h].
    op.register_fake(lambda x, rank: x.new_empty((int(mesh.size), *x.shape)))
    _OPS[ids] = op
    return op


def _selftest_bits(n: int, rows: int, cols: int, dtype: torch.dtype) -> np.ndarray:
    """Raw unsigned bit patterns identifying rank, row, and column.

    For `int32`, covers `bf16` subnormal low halves (`1..127`),
    high-vocab IDs (`0x00010001..0x0003C9FF`), negative subnormal halves
    (`0x80010001+`), and normal values. For `float32`, covers `-0.0`, `-inf`,
    `+inf`, qNaN payloads, f32 subnormals, and bf16-subnormal half patterns.
    """
    r = np.arange(n, dtype=np.uint32)[:, None]
    idx = np.arange(rows * cols, dtype=np.uint32)[None, :]
    if dtype == torch.int32:
        m = idx % 4
        c0 = ((r * 13 + idx // 4 + 1) % 127) + 1
        c1 = np.uint32(0x00010001) + ((r * 11003 + (idx // 4) * 173) % 0x0002C9FF)
        c2 = np.uint32(0x80010001) + ((r * 7 + idx // 4) % 126)
        c3 = ((r + 1) << 20) | ((idx + 1) << 4) | (r & 0xF)
        bits = np.where(m == 0, c0, np.where(m == 1, c1, np.where(m == 2, c2, c3)))
        return bits.astype(np.uint32).reshape(n, rows, cols)
    if dtype == torch.float32:
        m = (idx + r) % 8
        normal = (
            (r + ((idx // cols) % 4) * 32 + ((idx % cols) % 2) * 128)
            .astype(np.float32)
            .view(np.uint32)
        )
        bits = np.select(
            [m == 0, m == 1, m == 2, m == 3, m == 4, m == 5, m == 6],
            [
                np.uint32(0x80000000),  # -0.0
                np.uint32(0xFF800000),  # -inf
                np.uint32(0x7F800000),  # +inf
                np.uint32(0x7FC00001) + (r * 4 + (idx % 31)),  # qNaN payloads
                np.uint32(0x00000001) + ((r * 13 + idx // 8) % 126),  # +f32 subnormal
                np.uint32(0x80000001) + ((r * 13 + idx // 8) % 126),  # -f32 subnormal
                np.uint32(0x00010001)
                + ((r * 11003 + idx * 173) % 0x0002C9FF),  # bf16-subnormal halves
            ],
            default=normal,
        )
        return bits.astype(np.uint32).reshape(n, rows, cols)
    # bfloat16: normal integers below 256 (exact in bf16), compared by raw u16 bits.
    vals = (
        np.arange(n)[:, None, None]
        + (np.arange(rows)[None, :, None] % 4) * 32
        + (np.arange(cols)[None, None, :] % 2) * 128
    ).astype(np.float32)
    return (
        torch.from_numpy(vals)
        .to(torch.bfloat16)
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
    )


def _selftest(op: Any, rank: torch.Tensor, n: int, index: int) -> bool:
    """All-gathers blocks whose values identify rank, row and column; returns
    whether this rank received every block bit-identically in rank order
    (including `dim=-1` `movedim(0, 1).reshape`)."""
    ok = True
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows, cols, dtype in _SELFTEST_CASES:
            want_bits = _selftest_bits(n, rows, cols, dtype)
            if dtype == torch.bfloat16:
                np_in_dt, raw_torch_dt, raw_np_dt = np.int16, torch.int16, np.uint16
            elif dtype == torch.int32:
                np_in_dt, raw_torch_dt, raw_np_dt = np.int32, torch.int32, np.uint32
            else:
                np_in_dt, raw_torch_dt, raw_np_dt = np.float32, torch.int32, np.uint32
            mine = (
                torch.from_numpy(want_bits[index].view(np_in_dt).copy())
                .view(dtype)
                .to(rank.device)
            )
            out = op(mine, rank)
            got_bits = out.cpu().view(raw_torch_dt).numpy().view(raw_np_dt)
            ok = ok and bool(np.array_equal(got_bits, want_bits))
            want_neg1 = np.moveaxis(want_bits, 0, 1).reshape(rows, -1)
            got_neg1 = (
                out.movedim(0, 1)
                .reshape(rows, -1)
                .cpu()
                .view(raw_torch_dt)
                .numpy()
                .view(raw_np_dt)
            )
            ok = ok and bool(np.array_equal(got_neg1, want_neg1))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok


def prebuild_narrow_tp_all_gather(device: torch.device) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside
    Dynamo, after the model loads: it runs collectives and the kernel."""
    global _ARMED, _DONE
    if _DONE:
        return _ARMED is not None
    _DONE = True
    if not envs.TPU_PALLAS_NARROW_TP_AG:
        return False
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
        get_ep_group,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import (
        _gather_reasons,
        agreed_refusal_reason,
    )

    tp = parallel_state.get_tp_group()
    ep = get_ep_group()
    reason: str | None = None
    if int(tp.world_size) <= 1:
        reason = f"TP world size is {tp.world_size}"
    elif ep is None or int(ep.world_size) != int(tp.world_size):
        reason = (
            "EP group does not match TP group "
            f"(ep={None if ep is None else ep.world_size}, tp={tp.world_size})"
        )
    elif tuple(int(r) for r in ep.ranks) != tuple(int(r) for r in tp.ranks):
        reason = "EP group ranks differ from TP group ranks"
    index = ep_mesh_index() if reason is None else None
    if reason is None and index != int(tp.rank_in_group):
        # The kernel gathers in mesh order; the caller wants rank order.
        reason = f"mesh index {index} is not TP rank {tp.rank_in_group}"
    reason = agreed_refusal_reason(reason)
    mesh = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        if mesh is None:
            reason = "no EP mesh"
    reason = agreed_refusal_reason(reason)
    if reason is not None:
        logger.info_once("TP all-gathers stay on XLA's all-gather: %s.", reason)
        return False
    assert mesh is not None and index is not None
    op = _build_op(mesh, EP_AXIS_NAME)
    rank = torch.tensor([index], dtype=torch.int32, device=device)
    ok = _selftest(op, rank, int(mesh.size), index)
    seen = _gather_reasons(None if ok else f"mesh index {index} got a wrong block")
    if any(seen):
        raise RuntimeError(f"narrow_tp_all_gather: the self-test failed: {seen}")
    _ARMED = _Armed(op=op, ranks=tuple(int(r) for r in tp.ranks), rank=rank)
    logger.info_once(
        "TP all-gathers of rows up to %d bytes run on axis_all_gather "
        "(collective_id=%d) for 512B-aligned blocks up to %d bytes (n=%d).",
        MAX_ROW_BYTES,
        COLLECTIVE_ID,
        MAX_BLOCK_BYTES,
        int(mesh.size),
    )
    return True


def reset() -> None:
    """Forget the armed op, so the next engine arms again (reusing the cached
    op registered for the same mesh devices)."""
    global _ARMED, _DONE
    _ARMED, _DONE = None, False


def narrow_tp_all_gather(ranks: Any, x: torch.Tensor, dim: int) -> torch.Tensor | None:
    """`x` all-gathered along `dim` over the group of `ranks` by the armed op,
    or None when it is not armed for that group or `x` is not a narrow
    [tokens, h] block. Decided from dtype, row width and group only, so every
    bucket of a trace takes the same op; the op picks the kernel per bucket."""
    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if x.dim() != 2 or x.dtype not in _DTYPES:
        return None
    if x.shape[1] * x.element_size() > MAX_ROW_BYTES:
        return None
    gathered = armed.op(x.contiguous(), armed.rank)
    if dim % 2 == 0:
        return gathered.reshape(-1, x.shape[1])
    return gathered.movedim(0, 1).reshape(x.shape[0], -1)
