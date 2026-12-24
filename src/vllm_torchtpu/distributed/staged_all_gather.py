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
"""Arms the TP group's narrow all-gathers on staged_tp32's kernel.

A narrow all-gather moves a few rows of at most `MAX_ROW_BYTES` per rank, such
as a column-parallel layer's output or a vocab-parallel argmax's (value, index)
pairs, where XLA's 31-step ring costs ~30 us whatever the bytes. Armed like
`staged_all_reduce` (TPU_STAGED_TP32_COLLECTIVES, once per process, the same
decision on every rank), on the EP mesh, which must be the TP group in rank
order. One torch op serves every token bucket: inside the exported JAX
function the row count is static, and a block of at most `MAX_BLOCK_BYTES`
takes the staged kernel, any other XLA's all-gather. The kernel moves the
block's bytes as a bf16 [2, n] tile, so any 2- or 4-byte dtype gathers bit for
bit.
"""

import faulthandler
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::staged_tp32_all_gather"
# A row as wide as a TP32-sharded 8192-column bf16 activation; wider rows (the
# sequence-parallel activations) keep XLA's all-gather and its SparseCore
# offload.
MAX_ROW_BYTES = 512
# Blocks as large as the routing MoE's staged gather of 2 rows of 8192 bf16.
MAX_BLOCK_BYTES = 2 * 8192 * 2
_DTYPES = (torch.bfloat16, torch.float32, torch.int32)
# A wrong mesh or table hangs the kernel's barrier: dump every stack and exit.
SELFTEST_TIMEOUT_S = 300
# (rows, columns, dtype): staged bf16 and f32 blocks, and one block too small
# for the kernel's tile (XLA's all-gather).
_SELFTEST_CASES = (
    (64, 256, torch.bfloat16),
    (64, 2, torch.float32),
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
    """The bf16 [2, n] tile the kernel moves a block of `num_bytes` in, or
    None for a block it does not take: n a whole number of 128 lanes, and at
    most `MAX_BLOCK_BYTES`."""
    if not 0 < num_bytes <= MAX_BLOCK_BYTES or num_bytes % (2 * 2 * 128):
        return None
    return 2, num_bytes // 4


def gather_local(axis: str, table: np.ndarray, qs: tuple[int, ...]):
    """The per-rank body of the op, for `jax.shard_map` over `axis`:
    (x [r, h], rank int32 [1]) -> [32, r, h] in mesh order."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    from vllm_torchtpu.kernels.collectives import staged_tp32

    def local(x: jax.Array, rank: jax.Array) -> jax.Array:
        tile = staged_tile(x.size * x.dtype.itemsize)
        if tile is None or not staged_tp32.all_gather_fits(tile, jnp.bfloat16, qs):
            return lax.all_gather(x, axis)
        block = x.reshape(-1)
        if x.dtype != jnp.bfloat16:
            block = lax.bitcast_convert_type(block, jnp.bfloat16)
        row = jnp.asarray(table)[rank[0]]
        out = staged_tp32.all_gather(block.reshape(tile), row, qs)
        out = out.reshape(out.shape[0], -1, jnp.dtype(x.dtype).itemsize // 2)
        if x.dtype != jnp.bfloat16:
            out = lax.bitcast_convert_type(out, x.dtype)
        return out.reshape(out.shape[0], *x.shape)

    return local


def _build_op(mesh: Any, axis: str, table: np.ndarray, qs: tuple[int, ...]) -> Any:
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

    local = gather_local(axis, table, qs)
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
    # vLLM traces with a dynamic token dimension: [rows, h] -> [32, rows, h].
    op.register_fake(lambda x, rank: x.new_empty((int(mesh.size), *x.shape)))
    _OPS[ids] = op
    return op


def _selftest(op: Any, rank: torch.Tensor, n: int, index: int) -> bool:
    """All-gathers of blocks whose values identify rank, row and column;
    whether this rank got every block in rank order. Its hang watchdog
    replaces any faulthandler timer the process had set."""
    ok = True
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows, cols, dtype in _SELFTEST_CASES:
            # Integers below 256, exact in bf16.
            want = (
                np.arange(n)[:, None, None]
                + (np.arange(rows)[None, :, None] % 4) * 32
                + (np.arange(cols)[None, None, :] % 2) * 128
            ).astype(np.float32)
            mine = torch.from_numpy(want[index]).to(dtype).to(rank.device)
            out = op(mine, rank).to(torch.float32).cpu().numpy()
            ok = ok and bool(np.array_equal(out, want))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok


def prebuild_staged_all_gather(device: torch.device) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside
    Dynamo, after the model loads: it runs collectives and the kernel."""
    global _ARMED, _DONE
    if _DONE:
        return _ARMED is not None
    _DONE = True
    if not envs.TPU_STAGED_TP32_COLLECTIVES:
        return False
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
        mesh_device_attributes,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import (
        _agreed_reason,
        _gather_reasons,
    )
    from vllm_torchtpu.distributed.staged_all_reduce import _unsupported_world_reason
    from vllm_torchtpu.kernels.collectives import staged_tp32

    tp = parallel_state.get_tp_group()
    reason = _unsupported_world_reason()
    index = ep_mesh_index() if reason is None else None
    if reason is None and index != int(tp.rank_in_group):
        # The kernel gathers in mesh order; the caller wants rank order.
        reason = f"mesh index {index} is not TP rank {tp.rank_in_group}"
    reason = _agreed_reason(reason)
    mesh = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        assert mesh is not None  # the EP group exists
        # Every rank builds the same mesh, so they decide alike.
        reason = staged_tp32.unsupported_reason(mesh_device_attributes(mesh))
    if reason is not None:
        logger.info_once("TP all-gathers stay on XLA's all-gather: %s.", reason)
        return False
    assert mesh is not None and index is not None
    table, qs = staged_tp32.layout(
        staged_tp32.device_coords(mesh_device_attributes(mesh))
    )
    op = _build_op(mesh, EP_AXIS_NAME, table, qs)
    rank = torch.tensor([index], dtype=torch.int32, device=device)
    ok = _selftest(op, rank, int(mesh.size), index)
    seen = _gather_reasons(None if ok else f"mesh index {index} got a wrong block")
    if any(seen):
        raise RuntimeError(f"staged_all_gather: the self-test failed: {seen}")
    _ARMED = _Armed(op=op, ranks=tuple(int(r) for r in tp.ranks), rank=rank)
    logger.info_once(
        "TP all-gathers of rows up to %d bytes run on staged_tp32 for blocks up "
        "to %d bytes (stages %s).",
        MAX_ROW_BYTES,
        MAX_BLOCK_BYTES,
        staged_tp32.DEFAULT_STAGES,
    )
    return True


def reset() -> None:
    """Forget the armed op, so the next engine arms again (and refuses a mesh
    other than the one the op was registered for, `_build_op`)."""
    global _ARMED, _DONE
    _ARMED, _DONE = None, False


def staged_all_gather(ranks: Any, x: torch.Tensor, dim: int) -> torch.Tensor | None:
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
