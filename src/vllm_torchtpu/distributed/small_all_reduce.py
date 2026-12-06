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
"""Arms the TP all-reduce of small tensors on kernels/collectives/small_all_reduce.

With TPU_SMALL_ALL_REDUCE_MAX_BYTES > 0, `TPUModelRunner.load_model` arms one
op per process (`prebuild_small_all_reduce`, outside Dynamo: it runs
collectives), and `TpuDeviceCommunicator.all_reduce` hands it every 2-D bf16
all-reduce over the armed group whose hidden size the kernel splits. The op is
one exported JAX program for every row count: at most max_bytes per device
runs the Pallas kernel, anything larger a psum, and that choice is made on the
static shape inside the program, so a trace with a symbolic token count still
picks per bucket. Every rank must arm alike (a rank that does not would leave
its peers in the kernel's barrier), so the ranks agree on a refusal reason and
run a self-test on exact sums before the op is used.

The op runs on the EP mesh (`build_ep_mesh`), so it needs the TP group to be
the EP group and the whole world, as kernels/experimental/moe_tp_decode does.
"""

import faulthandler
from typing import Any, NamedTuple

import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::small_all_reduce"
# A wrong rank or mesh hangs the self-test in the barrier: dump every stack and
# exit instead.
SELFTEST_TIMEOUT_S = 300


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    n: int
    rank: torch.Tensor  # int32 [1]: this process's mesh index
    max_bytes: int = 0
    hypercube_max_bytes: int = 0


_ARMED: _Armed | None = None
_REFUSED: str | None = None


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    tp = parallel_state.get_tp_group()
    if tp.world_size == 1:
        return "the TP group has one device"
    ep = get_ep_group()
    if ep is None:
        return "expert parallelism is off (the op runs on the EP mesh)"
    tp_ranks = tuple(int(r) for r in tp.ranks)
    if tp_ranks != tuple(int(r) for r in ep.ranks):
        return f"the TP ranks {tp_ranks} are not the EP ranks {tuple(ep.ranks)}"
    if len(tp_ranks) != int(dist.get_world_size()):
        return "the TP group does not span the whole torch.distributed world"
    return None


def _hypercube_reason(mesh: Any) -> str | None:
    """Why the hypercube kernel cannot run on `mesh`, or None: it needs the 8
    cores of one tpu7x 2x2x1 host (4 chips x 2 TensorCores) in ascending
    device id, so mesh index 2k and 2k + 1 are the cores of chip k."""
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.distributed.chip_topology import get_chip_topology

    if pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X:
        return "not a tpu7x"
    topology = get_chip_topology()
    if topology is None or (topology.num_chips, topology.cores_per_chip) != (4, 2):
        return "not 4 chips of 2 TensorCores"
    ids = [int(d.id) for d in mesh.devices.flat]
    if ids != sorted(ids):
        return f"the EP mesh is not in ascending device id: {ids}"
    return None


def _gather(obj: Any) -> list[Any]:
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [obj]
    from vllm.distributed.parallel_state import get_world_group

    seen: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(seen, obj, group=get_world_group().cpu_group)
    return seen


def _agreed_reason(reason: str | None) -> str | None:
    """Refuse on every rank if one refuses."""
    seen = _gather(reason)
    refused = {r: why for r, why in enumerate(seen) if why is not None}
    if not refused:
        return None
    if len(refused) == len(seen) and len(set(refused.values())) == 1:
        return seen[0]
    return f"ranks disagree: {refused}"


def _build_op(
    mesh: Any, axis_name: str, max_bytes: int, hypercube_max_bytes: int = 0
) -> Any:
    import functools

    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    n = int(mesh.shape[axis_name])
    body = functools.partial(
        kernel.all_reduce,
        axis_name=axis_name,
        n=n,
        max_bytes=max_bytes,
        hypercube_max_bytes=hypercube_max_bytes,
    )
    spec = P(axis_name)
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    # PartitionSpecs, as other jax_op call sites pass them (torch_tpu's
    # annotation is narrower).
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, rank: torch.empty_like(x))
    return op


def selftest_inputs(n: int, m: int, h: int):
    """[n, m, h] f32 small integers whose partial and full sums are exact in
    bf16 and differ between rows, column chunks and ranks."""
    import numpy as np

    d = np.arange(n)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :] // 128
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)


def selftest_rows(max_bytes: int, h: int, hypercube_max_bytes: int = 0) -> list[int]:
    """Row counts that exercise each path: the kernel (whole and padded row
    tiles), the hypercube kernel (first and last row counts it takes) and
    the psum above both."""
    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    tr = kernel.tile_rows()
    top = max(max_bytes // (h * 2), 0)
    rows = {tr, max(tr // 2, 1), top, top + 1}
    if hypercube_max_bytes > max_bytes:
        hc_top = hypercube_max_bytes // (h * 2) // tr * tr
        rows |= {top // tr * tr + tr, hc_top, hc_top + 1}
    return sorted(r for r in rows if r >= 1)


def _selftest(
    armed: _Armed, mesh_index: int, device: torch.device, hidden_sizes: tuple[int, ...]
) -> list:
    """Run the op on exact sums for each self-test row count; returns this
    rank's failing (rows, hidden). Collective: every rank makes the same calls."""
    import numpy as np

    failures = []
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for h in hidden_sizes:
            for m in selftest_rows(armed.max_bytes, h, armed.hypercube_max_bytes):
                x = selftest_inputs(armed.n, m, h)
                mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
                out = armed.op(mine, armed.rank).to(torch.float32).cpu().numpy()
                if not np.array_equal(out, x.sum(0)):
                    failures.append((m, h))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return failures


def prebuild_small_all_reduce(
    device: torch.device, hidden_sizes: tuple[int, ...]
) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside
    Dynamo: it runs collectives. The self-test covers each of hidden_sizes
    (the model's all-reduced widths) that the kernel splits."""
    global _ARMED, _REFUSED
    max_bytes = envs.TPU_SMALL_ALL_REDUCE_MAX_BYTES
    hc_bytes = envs.TPU_HYPERCUBE_ALL_REDUCE_MAX_BYTES
    if _ARMED is not None or _REFUSED is not None or max(max_bytes, hc_bytes) <= 0:
        return _ARMED is not None

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
    )

    reason = _agreed_reason(_unsupported_world_reason())
    if reason is not None:
        _REFUSED = reason
        logger.warning(
            "TPU_SMALL_ALL_REDUCE_MAX_BYTES=%d / TPU_HYPERCUBE_ALL_REDUCE_MAX_BYTES"
            "=%d is set, but the TP all-reduce keeps the group's collective: %s.",
            max_bytes,
            hc_bytes,
            reason,
        )
        return False

    from vllm.distributed import parallel_state

    mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
    mesh_index = ep_mesh_index()
    assert mesh is not None and mesh_index is not None
    if hc_bytes > 0:
        # build_ep_mesh gives every rank the same mesh; agree anyway.
        hc_reason = _agreed_reason(_hypercube_reason(mesh))
        if hc_reason is not None:
            logger.warning(
                "TPU_HYPERCUBE_ALL_REDUCE_MAX_BYTES=%d is set, but the "
                "hypercube all-reduce is off: %s.",
                hc_bytes,
                hc_reason,
            )
            hc_bytes = 0
    hc_bytes = max(hc_bytes, 0)
    tp = parallel_state.get_tp_group()
    armed = _Armed(
        op=_build_op(mesh, EP_AXIS_NAME, max(max_bytes, 0), hc_bytes),
        ranks=tuple(int(r) for r in tp.ranks),
        n=int(mesh.shape[EP_AXIS_NAME]),
        rank=torch.tensor([mesh_index], dtype=torch.int32, device=device),
        max_bytes=max(max_bytes, 0),
        hypercube_max_bytes=hc_bytes,
    )
    n = armed.n
    tested = tuple(sorted({int(h) for h in hidden_sizes if int(h) % (n * 128) == 0}))
    try:
        mine: Any = _selftest(armed, mesh_index, device, tested)
    except Exception as exc:  # noqa: BLE001 - refuse rather than crash the load
        # A compile error is the same on every rank, so no rank is left
        # waiting in the kernel.
        mine = f"{type(exc).__name__}: {str(exc)[:300]}"
    failures = _gather(mine)
    bad = {r: f for r, f in enumerate(failures) if f}
    if bad:
        _REFUSED = f"self-test failed: {bad}"
        logger.error(
            "TPU_SMALL_ALL_REDUCE_MAX_BYTES: the kernels' self-test failed on "
            "(rank: [(rows, hidden)]) %s; the TP all-reduce keeps the group's "
            "collective.",
            bad,
        )
        return False
    _ARMED = armed
    logger.info(
        "TP all-reduce of at most %d bytes per device runs on the small "
        "all-reduce kernel, of at most %d bytes on the hypercube kernel (%d "
        "ranks, mesh index %d, self-test passed for hidden sizes %s).",
        armed.max_bytes,
        armed.hypercube_max_bytes,
        armed.n,
        mesh_index,
        tested,
    )
    return True


def armed_hypercube_max_bytes() -> int:
    """The hypercube kernel's byte limit when the op is armed with it, else
    0. Other ops on the EP mesh (the fused MoE decode op's GMM-path
    all-reduce) use the kernel only then, after its self-test."""
    armed = _ARMED
    return armed.hypercube_max_bytes if armed is not None else 0


@torch.compiler.assume_constant_result
def _log_dispatch(hidden: int) -> None:
    """Trace-time log; takes no symbolic values."""
    logger.info_once(
        "TP all-reduce of hidden size %d dispatched to the small all-reduce op.",
        hidden,
    )


def _eligible(armed: _Armed, x: torch.Tensor) -> bool:
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    h = x.shape[-1]
    # The hidden size is static (only the token count is traced symbolic).
    if not isinstance(h, int):
        return False
    return h % (armed.n * 128) == 0


def maybe_small_all_reduce(ranks: Any, x: torch.Tensor) -> torch.Tensor | None:
    """The all-reduce of x over `ranks` on the armed op, or None when it is
    not armed for that group or x is not a 2-D bf16 tensor with a hidden size
    the kernel splits (the op itself takes psum above max_bytes)."""
    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if not _eligible(armed, x):
        return None
    _log_dispatch(int(x.shape[-1]))
    return armed.op(x.contiguous(), armed.rank)
