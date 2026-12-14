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
"""Runs small TP all-reduces on the recursive-doubling Pallas kernel
(`kernels/collectives/small_all_reduce.py`; TPU_SMALL_ALL_REDUCE=0 turns it off).

`TPUModelRunner.load_model` arms it once per process, collectively: every rank
must make the same decision, since a rank that skips the kernel leaves its
peers in the kernel's barrier. Arming needs the TP group to be the EP group
and the whole world, so the op runs on the EP mesh (ascending device id), on
tpu7x, where the kernel and its size threshold were measured.

One op serves every token bucket: torch_tpu exports one program per bucket,
where the row count is static, and the op's JAX body picks the kernel for a
block of at most `MAX_BYTES` and `psum` over the same mesh otherwise. The
compiled graph therefore calls the op, and reads its rank operand, for every
bucket alike.
"""

import faulthandler
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::small_all_reduce"
# A wrong rank or mesh hangs the self-test in the kernel's barrier: dump every
# stack and exit instead.
SELFTEST_TIMEOUT_S = 300


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    rank: torch.Tensor  # this rank's mesh index, int32 [1, 1]


_ARMED: _Armed | None = None
# Why arming refused, once it has; arming runs at most once per process.
_REFUSED: str | None = None


def _chip_version() -> Any:
    from jax.experimental.pallas import tpu as pltpu

    # The worker owns the TPU by the time the model loads.
    return pltpu.get_tpu_info().chip_version


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group
    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    tp = get_tp_group()
    if tp.world_size == 1:
        return "tensor parallelism is off"
    ep = get_ep_group()
    if ep is None:
        return "there is no expert-parallel group (a dense model)"
    if list(tp.ranks) != list(ep.ranks):
        return f"the TP ranks {list(tp.ranks)} are not the EP ranks {list(ep.ranks)}"
    if int(tp.world_size) != int(dist.get_world_size()):
        return "the TP group does not span the whole torch.distributed world"
    if not kernel.supports_ranks(int(tp.world_size)):
        return f"the kernel needs a power-of-two group, not {tp.world_size} ranks"
    from jax.experimental.pallas import tpu as pltpu

    chip = _chip_version()
    if chip != pltpu.ChipVersion.TPU_7X:
        return f"the kernel and its size threshold are measured on tpu7x, not {chip}"
    return None


def _build_op(mesh: Any) -> Any:
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    axis = mesh.axis_names[0]
    n = int(mesh.size)
    spec = P(axis)

    def body(x, rank):
        rows, hidden = x.shape  # static: one exported program per bucket
        if kernel.takes(n, rows, hidden, x.dtype):
            return kernel.small_all_reduce(x, rank, num_ranks=n)
        return lax.psum(x, axis)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
    )
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x, rank: torch.empty_like(x))
    return op


def _selftest(op: Any, rank: torch.Tensor, mesh_index: int, n: int) -> bool:
    """One kernel-sized all-reduce of inputs whose sums are exact in bf16.
    Collective: every rank makes the same call."""
    rows, hidden = 16, 1024
    base = np.arange(rows * hidden, dtype=np.float32).reshape(rows, hidden) % 64
    mine = torch.from_numpy(base + mesh_index).to(torch.bfloat16).to(rank.device)
    want = n * base + n * (n - 1) / 2
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        got = op(mine, rank).to(torch.float32).cpu().numpy()
    finally:
        faulthandler.cancel_dump_traceback_later()
    return bool(np.array_equal(got, want))


def prebuild_small_all_reduce(device: torch.device) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside Dynamo:
    it runs collectives."""
    global _ARMED, _REFUSED
    if _ARMED is not None or _REFUSED is not None or not envs.TPU_SMALL_ALL_REDUCE:
        return _ARMED is not None

    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import (
        _agreed_reason,
        _unordered_mesh_reason,
    )
    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    reason = _agreed_reason(_unsupported_world_reason())
    mesh = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        assert mesh is not None
        # build_ep_mesh gives every rank the same mesh, so they decide alike.
        reason = _unordered_mesh_reason(mesh)
    if reason is not None:
        _REFUSED = reason
        logger.info_once("TP all-reduces keep vLLM's all-reduce: %s.", reason)
        return False
    assert mesh is not None

    mesh_index = ep_mesh_index()
    assert mesh_index is not None
    rank = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
    op = _build_op(mesh)
    n = int(mesh.size)
    ok = _agreed_reason(
        None if _selftest(op, rank, mesh_index, n) else f"mesh index {mesh_index}"
    )
    if ok is not None:
        raise RuntimeError(f"small all-reduce: the self-test failed ({ok})")
    tp = get_tp_group()
    _ARMED = _Armed(op=op, ranks=tuple(int(r) for r in tp.ranks), rank=rank)
    logger.info_once(
        "TP all-reduces of bf16 blocks up to %d bytes per rank run on the "
        "recursive-doubling Pallas kernel over %d ranks.",
        kernel.MAX_BYTES,
        n,
    )
    return True


def reset() -> None:
    """Forget the armed op: it holds the engine's mesh and rank tensor."""
    global _ARMED, _REFUSED
    _ARMED = None
    _REFUSED = None


def small_all_reduce_or_none(ranks: Any, x: torch.Tensor) -> torch.Tensor | None:
    """`x` all-reduced over `ranks` through the armed op, or None for vLLM's
    all-reduce. Only inside a compiled graph, where the op's program is built
    per bucket; the checks are on properties fixed for the traced program."""
    armed = _ARMED
    if (
        armed is None
        or tuple(int(r) for r in ranks) != armed.ranks
        or not torch.compiler.is_compiling()
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or x.shape[1] % 128 != 0
    ):
        return None
    return armed.op(x, armed.rank)
