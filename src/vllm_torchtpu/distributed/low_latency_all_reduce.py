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
"""A Pallas all-reduce for the decode-sized TP all-reduces of a model.

XLA's TPU all-reduce runs a ring: 2 (n - 1) dependent steps, which at decode
payloads (tens of KiB) are all latency. The butterfly all-reduce of
`kernels/collectives/butterfly_all_reduce.py` takes log2(n) exchanges.
`LowLatencyAllReduce` runs a model's compiled bf16 [tokens, hidden] TP
all-reduces of up to `MAX_KERNEL_BYTES` per rank on it and leaves every larger
one to vLLM's all-reduce. The choice is a guard on the token count, which the
backbone warmup traces each side of (compilation/shape_variants.py); the op
takes no operand but the tensor (the kernel reads its rank from the mesh), so
both traces have the same inputs. A model opts in through
`SupportsModelAllReduce`; `TPU_LOW_LATENCY_ALL_REDUCE=0` keeps XLA's
all-reduce for every call.

Every rank holds the same bf16 result, but not the ring's: outputs are not
bit-identical to XLA's all-reduce.
"""

import faulthandler
from collections.abc import Sequence
from typing import Any

import jax
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.config import VllmConfig
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_mesh_index, get_ep_group
from vllm_torchtpu.kernels.collectives import butterfly_all_reduce as butterfly
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::low_latency_all_reduce"
# A wrong rank or mesh hangs the self-test's all-reduce: dump every stack and
# exit instead.
SELFTEST_TIMEOUT_S = 300

# The largest payload the butterfly all-reduce takes. Fitted on tpu7x, 4 ranks
# over 2 chips (chained bf16 [m, 2048] calls, 64-256 KiB): XLA's ring costs
# 10.4 us + 8.4 ns/KiB, the kernel 4.1 us + 24.5 ns/KiB, so they cross near
# 390 KiB. Token buckets double, and 256 KiB is the last one below it.
MAX_KERNEL_BYTES = 256 * 1024

# One jax_op per mesh: torch_tpu registers each name once.
_OPS: dict[Any, Any] = {}


def _unsupported_reason() -> str | None:
    """Why the kernel cannot serve this deployment, or None. Read from the
    config alone, so every rank decides alike before any collective."""
    if not envs.TPU_LOW_LATENCY_ALL_REDUCE:
        return "TPU_LOW_LATENCY_ALL_REDUCE is off"
    tp = parallel_state.get_tp_group()
    if tp.world_size < 2:
        return "the TP group has one device"
    ep = get_ep_group()
    if ep is None:
        # The kernel addresses its peers on the EP mesh.
        return "expert parallelism is off"
    tp_ranks = tuple(int(r) for r in tp.ranks)
    if tp_ranks != tuple(int(r) for r in ep.ranks):
        return f"the TP ranks {tp_ranks} are not the EP ranks (needs dp 1, pcp 1)"
    if len(tp_ranks) != torch.distributed.get_world_size():
        return "the TP group does not span the whole torch.distributed world"
    return None


def _kernel_rows(vllm_config: VllmConfig, n: int, hidden: int) -> list[int] | str:
    """The compiled token buckets of at most MAX_KERNEL_BYTES, which the
    Pallas all-reduce serves, or why it cannot serve all of them."""
    info = pltpu.get_tpu_info()
    sizes = vllm_config.compilation_config.compile_sizes or []
    rows = sorted(int(m) for m in sizes if int(m) * hidden * 2 <= MAX_KERNEL_BYTES)
    if not rows:
        return f"no compiled token bucket of [tokens, {hidden}] is {MAX_KERNEL_BYTES} B"
    unsupported = [m for m in rows if not butterfly.supported(n, m, hidden, info)]
    if unsupported:
        return f"[{unsupported}, {hidden}] does not split over {n} ranks"
    return rows


def _get_op(mesh: Any) -> Any:
    """The op over `mesh`. torch_tpu exports a program per input shape, so the
    kernel's geometry is static in each."""
    op = _OPS.get(mesh)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    n = int(mesh.size)

    def body(x):
        return butterfly.all_reduce_call(axis, n, *x.shape)(x)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=P(axis), out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array) -> jax.Array:
        return sharded(jax.device_put(x, NamedSharding(mesh, P(axis))))

    op = pallas.jax_op(
        OP_NAME + (f"_{len(_OPS)}" if _OPS else ""),
        fn,
        mesh=mesh,
        input_partition_specs=(P(axis),),
        output_partition_specs=P(axis),
    )
    # vLLM traces with a dynamic token dimension; rows in == rows out.
    op.register_fake(lambda x: torch.empty_like(x))
    _OPS[mesh] = op
    return op


def _gather(obj) -> list:
    """all_gather_object over the TP group's CPU group."""
    tp = parallel_state.get_tp_group()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, obj, group=tp.cpu_group)
    return seen


class LowLatencyAllReduce:
    """`tpu_communicator.ModelAllReduce` for the TP group's compiled bf16
    [tokens, hidden] all-reduces: the butterfly all-reduce up to
    `MAX_KERNEL_BYTES`, XLA's above."""

    def __init__(self) -> None:
        self._op: Any = None
        self._rows: tuple[int, ...] = ()
        self._hidden = 0

    def setup(
        self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
    ) -> Sequence[int] | None:
        reason = _unsupported_reason()
        n = parallel_state.get_tp_group().world_size
        hidden = int(vllm_config.model_config.get_hidden_size())
        rows = reason or _kernel_rows(vllm_config, n, hidden)
        if isinstance(rows, str):
            logger.info("Low-latency all-reduce is off: %s.", rows)
            return None
        mesh = build_ep_mesh()  # collective: every rank gets here or none does
        mesh_index = ep_mesh_index()
        assert mesh is not None and mesh_index is not None
        indices = sorted(_gather(mesh_index))
        if indices != list(range(n)):
            # The kernel addresses its partners by mesh index.
            raise RuntimeError(f"low-latency all-reduce: mesh indices {indices}")
        self._op = _get_op(mesh)
        self._rows = tuple(rows)
        self._hidden = hidden
        failures = self._selftest(mesh_index, device)
        seen = _gather(failures)
        if any(seen):
            raise RuntimeError(
                "low-latency all-reduce: the self-test failed (per rank, failing "
                f"token counts): {seen}"
            )
        logger.info(
            "Low-latency all-reduce serves the TP all-reduces of %s tokens "
            "(hidden %d, %d ranks, mesh index %d).",
            rows,
            hidden,
            n,
            mesh_index,
        )
        return tuple(int(r) for r in parallel_state.get_tp_group().ranks)

    def _selftest(self, mesh_index: int, device) -> list[int]:
        """Run the op on partials whose sums are exact in bf16 at every served
        token count; returns this rank's failing counts. Collective: every
        rank makes the same calls. A wrong mesh hangs instead."""
        n = parallel_state.get_tp_group().world_size
        failures = []
        faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
        try:
            for m in self._rows:
                x = butterfly.selftest_inputs(n, m, self._hidden)
                mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
                out = self._op(mine).to(torch.float32).cpu().numpy()
                if not butterfly.selftest_ok(x, out):
                    failures.append(m)
        finally:
            faulthandler.cancel_dump_traceback_later()
        return failures

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        # Only inside the backbone warmup, where each side of the token-count
        # guard gets its own trace; eager callers (a vision tower) and other
        # compiles (a drafter) keep vLLM's all-reduce.
        if not torch.compiler.is_compiling() or not shape_variants.in_warmup():
            return None
        if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != self._hidden:
            return None
        # Setup admits every compiled bucket up to the largest it serves.
        if x.shape[0] > self._rows[-1]:
            return None
        return self._op(x)
