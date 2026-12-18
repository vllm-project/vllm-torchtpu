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
"""Arms the TP group's decode-sized all-reduces on staged_tp32's kernel.

`TPUModelRunner.load_model` arms it once per process
(TPU_STAGED_TP32_COLLECTIVES); every rank makes the same decision. The op runs
on the EP mesh, so it needs the EP group to be the TP group and the whole
world, and that mesh to be the 32 TensorCores of a 2x2x4 slice. One torch op
serves every token bucket: inside the exported JAX function the row count is
static, and a partial of up to `MAX_ROWS` rows takes the staged kernel, any
other the XLA all-reduce (`lax.psum`) the group would have run.
"""

import faulthandler
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::staged_tp32_all_reduce"
# Chained bf16 [R, 8192] all-reduces over 32 TensorCores, us per call, staged
# vs XLA: R=32 23.5 vs 28.0, R=64 30.1 vs 39.1, R=128 50.5 vs 49.4.
MAX_ROWS = 64
# A wrong mesh or table hangs the kernel's barrier: dump every stack and exit.
SELFTEST_TIMEOUT_S = 300
_SELFTEST_ROWS = (16, 64)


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


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    tp = parallel_state.get_tp_group()
    ep = get_ep_group()
    if ep is None:
        return "expert parallelism is off (the op runs on the EP mesh)"
    if list(ep.ranks) != list(tp.ranks):
        return (
            f"the EP ranks {list(ep.ranks)} differ from the TP ranks {list(tp.ranks)}"
        )
    if int(tp.world_size) != int(dist.get_world_size()):
        return "the TP group does not span the whole torch.distributed world"
    return None


def _build_op(mesh: Any, axis: str, table: np.ndarray) -> Any:
    ids = tuple(int(d.id) for d in mesh.devices.flat)
    if ids in _OPS:
        return _OPS[ids]
    if _OPS:
        raise RuntimeError(
            f"{OP_NAME} is registered for devices {next(iter(_OPS))}, not {ids}"
        )
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels.collectives import staged_tp32

    def local(x: jax.Array, rank: jax.Array) -> jax.Array:
        if x.shape[0] <= MAX_ROWS and staged_tp32.all_reduce_fits(x.shape, x.dtype):
            return staged_tp32.all_reduce(x, jnp.asarray(table)[rank[0]])
        return lax.psum(x, axis)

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
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x, rank: torch.empty_like(x))
    _OPS[ids] = op
    return op


def _selftest(op: Any, rank: torch.Tensor, n: int, index: int, hidden: int) -> bool:
    """All-reduces of integer partials whose sums are exact in bf16 and differ
    by rank, row and column block; whether this rank got every exact sum. Its
    hang watchdog replaces any faulthandler timer the process had set."""
    ok = True
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for m in _SELFTEST_ROWS:
            rows = np.arange(m)[:, None]
            cols = np.arange(hidden)[None, :] // 128
            parts = np.stack(
                [((d + 1) * 3 + rows * 5 + cols * 7) % 11 - 5 for d in range(n)]
            ).astype(np.float32)
            mine = torch.from_numpy(parts[index]).to(torch.bfloat16).to(rank.device)
            out = op(mine, rank).to(torch.float32).cpu().numpy()
            ok = ok and bool(np.array_equal(out, parts.sum(0)))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok


def prebuild_staged_all_reduce(device: torch.device, hidden_size: int) -> bool:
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
    from vllm_torchtpu.kernels.collectives import staged_tp32

    reason = _agreed_reason(_unsupported_world_reason())
    mesh = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        assert mesh is not None  # the EP group exists
        # Every rank builds the same mesh, so they decide alike.
        reason = staged_tp32.unsupported_reason(mesh_device_attributes(mesh))
    if reason is None and not staged_tp32.all_reduce_fits(
        (MAX_ROWS, hidden_size), np.dtype("bfloat16")
    ):
        reason = f"hidden size {hidden_size} does not split into 32 column blocks"
    if reason is not None:
        logger.info_once("TP all-reduces stay on XLA's all-reduce: %s.", reason)
        return False
    assert mesh is not None
    table, _ = staged_tp32.layout(
        staged_tp32.device_coords(mesh_device_attributes(mesh))
    )
    index = ep_mesh_index()
    assert index is not None
    op = _build_op(mesh, EP_AXIS_NAME, table)
    rank = torch.tensor([index], dtype=torch.int32, device=device)
    ok = _selftest(op, rank, int(mesh.size), index, hidden_size)
    seen = _gather_reasons(None if ok else f"mesh index {index} got a wrong sum")
    if any(seen):
        raise RuntimeError(f"staged_all_reduce: the self-test failed: {seen}")
    tp = parallel_state.get_tp_group()
    _ARMED = _Armed(op=op, ranks=tuple(int(r) for r in tp.ranks), rank=rank)
    logger.info_once(
        "TP all-reduces of up to %d bf16 rows run on staged_tp32 (stages %s); "
        "mesh index %d.",
        MAX_ROWS,
        staged_tp32.DEFAULT_STAGES,
        index,
    )
    return True


def reset() -> None:
    """Forget the armed op, so the next engine arms again (and refuses a mesh
    other than the one the op was registered for, `_build_op`)."""
    global _ARMED, _DONE
    _ARMED, _DONE = None, False


def staged_all_reduce(ranks: Any, x: torch.Tensor) -> torch.Tensor | None:
    """`x` all-reduced over the group of `ranks` by the armed op, or None
    when it is not armed for that group or `x` is not a bf16 [tokens, hidden]
    partial. Decided from dtype, hidden size and group only, so every bucket
    of a trace takes the same op; the op picks the kernel per bucket."""
    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] % (32 * 128):
        return None
    return armed.op(x, armed.rank)
