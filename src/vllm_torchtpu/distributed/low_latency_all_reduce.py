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
"""Arms the TP group's decode-sized all-reduces on low-latency Pallas kernels.

`TPUModelRunner.load_model` arms it once per process
(TPU_LOW_LATENCY_ALL_REDUCE); every rank must make the same decision. It arms
on tpu7x with at most 4 TP ranks, the layout the kernels' row thresholds were
measured on. The op runs on the EP mesh, whose DeviceAssignment every Pallas
kernel of a compiled module has to share, so it needs the EP group to be the
TP group and the whole world. One torch op serves every token bucket: inside
the exported JAX function the row count is static, and
`kernels/collectives/low_latency_all_reduce.all_reduce` picks the kernel for
it, or `lax.psum`, the XLA all-reduce the group would have run. The op also
reads the step's (valid, padded) token counts from the token padding state
(`layers/adapter/token_padding.py`), so the one-shot kernel sends only the
rows that hold valid tokens; without that state it sends every row.
"""

import faulthandler
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::low_latency_all_reduce"
# The TP sizes the kernels' row thresholds were measured at.
_MAX_RANKS = 4
# A wrong rank or mesh hangs the kernel's barrier: dump every stack and exit.
SELFTEST_TIMEOUT_S = 300
# The self-test's (rows, valid rows): one per kernel and one-shot fold.
_SELFTEST_ROWS = ((16, 16), (16, 4), (16, 8), (64, 64))


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    # This rank's mesh index, int32 [1, 1]: data, so every rank traces the
    # same program.
    rank: torch.Tensor
    # The step's packed token counts, int32 [1], updated in place.
    counts: torch.Tensor


_ARMED: _Armed | None = None
# Arming runs at most once per process.
_DONE = False


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    tp = parallel_state.get_tp_group()
    if int(tp.world_size) == 1:
        return "the TP group has one rank"
    ep = get_ep_group()
    if ep is None:
        return "expert parallelism is off (the op runs on the EP mesh)"
    if list(ep.ranks) != list(tp.ranks):
        return (
            f"the EP ranks {list(ep.ranks)} differ from the TP ranks {list(tp.ranks)}"
        )
    if int(tp.world_size) != int(dist.get_world_size()):
        return "the TP group does not span the whole torch.distributed world"
    if int(tp.world_size) > _MAX_RANKS:
        # One-shot sends n - 1 partials per rank: its crossover moves with n.
        return f"the TP group has {tp.world_size} ranks, more than {_MAX_RANKS}"
    from jax.experimental.pallas import tpu as pltpu

    chip = pltpu.get_tpu_info().chip_version
    if chip != pltpu.ChipVersion.TPU_7X:
        return f"the row thresholds are measured on tpu7x, not {chip}"
    return None


def _build_op(mesh: Any, axis: str) -> Any:
    import functools

    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels.collectives import low_latency_all_reduce as kernel

    specs = (P(axis), P(axis), P(axis))
    body = functools.partial(kernel.all_reduce, axis=axis, n=int(mesh.size))
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array, counts: jax.Array) -> jax.Array:
        return sharded(
            *(
                jax.device_put(a, NamedSharding(mesh, s))
                for a, s in zip((x, rank, counts), specs)
            )
        )

    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x, rank, counts: torch.empty_like(x))
    return op


def _selftest(op: Any, rank: torch.Tensor, n: int, index: int, hidden: int) -> bool:
    """All-reduces of integer partials whose sums are exact in bf16 and differ
    by rank, row and column block; whether this rank got every exact sum (and
    +0 in a fold's padding rows)."""
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.collectives import low_latency_all_reduce as kernel
    from vllm_torchtpu.layers.adapter.token_padding import pack_token_counts

    ok = True
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for m, valid in _SELFTEST_ROWS:
            rows = np.arange(m)[:, None]
            cols = np.arange(hidden)[None, :] // 128
            parts = np.stack(
                [((d + 1) * 3 + rows * 5 + cols * 7) % 11 - 5 for d in range(n)]
            ).astype(np.float32)
            mine = torch.from_numpy(parts[index]).to(torch.bfloat16).to(rank.device)
            counts = torch.tensor(
                [pack_token_counts(valid, m)], dtype=torch.int32, device=rank.device
            )
            out = op(mine, rank, counts).to(torch.float32).cpu().numpy()
            want = parts.sum(0)
            folds = kernel.fold_factors(n, m, hidden, jnp.bfloat16)
            if any(valid <= m // k for k in folds):  # a fold zeroes the padding
                want[valid:] = 0
            ok = ok and bool(np.array_equal(out, want))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok


def prebuild_low_latency_all_reduce(device: torch.device, hidden: int) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside
    Dynamo, after the model loads: it runs collectives and the kernel, whose
    self-test runs at the model's hidden size."""
    global _ARMED, _DONE
    if _DONE:
        return _ARMED is not None
    _DONE = True
    if not envs.TPU_LOW_LATENCY_ALL_REDUCE:
        return False
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import (
        _agreed_reason,
        _gather_reasons,
    )
    from vllm_torchtpu.kernels.collectives.low_latency_all_reduce import MAX_ROWS
    from vllm_torchtpu.layers.adapter import token_padding

    reason = _agreed_reason(_unsupported_world_reason())
    if reason is not None:
        logger.info_once("TP all-reduces stay on XLA's all-reduce: %s.", reason)
        return False
    mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
    index = ep_mesh_index()
    assert mesh is not None and index is not None  # the EP group exists
    op = _build_op(mesh, EP_AXIS_NAME)
    rank = torch.tensor([[index]], dtype=torch.int32, device=device)
    ok = _selftest(op, rank, int(mesh.size), index, hidden)
    seen = _gather_reasons(None if ok else f"mesh index {index} got a wrong sum")
    if any(seen):
        raise RuntimeError(f"low_latency_all_reduce: the self-test failed: {seen}")
    tp = parallel_state.get_tp_group()
    counts = token_padding.get_local_token_counts()
    # Padded 0 matches no partial's rows: every row is sent.
    valid_rows = counts is not None
    if counts is None:
        counts = torch.zeros(1, dtype=torch.int32, device=device)
    _ARMED = _Armed(
        op=op, ranks=tuple(int(r) for r in tp.ranks), rank=rank, counts=counts
    )
    logger.info(
        "TP all-reduces of up to %d bf16 rows run on the low-latency kernels: "
        "%d devices %s, mesh index %d, %s.",
        MAX_ROWS,
        int(mesh.size),
        [int(d.id) for d in mesh.devices.flat],
        index,
        "valid rows only" if valid_rows else "every row (no token padding state)",
    )
    return True


def low_latency_all_reduce(ranks: Any, x: torch.Tensor) -> torch.Tensor | None:
    """`x` all-reduced over the group of `ranks` by the armed op, or None
    when it is not armed for that group or `x` is not a bf16 [tokens, hidden]
    partial. Decided from dtype and rank only, so every bucket of a trace
    takes the same path; the op picks the kernel per bucket."""
    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 128:
        return None
    return armed.op(x, armed.rank, armed.counts)
