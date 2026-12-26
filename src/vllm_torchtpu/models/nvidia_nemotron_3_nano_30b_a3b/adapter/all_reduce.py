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
"""NemotronH's TP all-reduce of decode-sized tensors (`ModelAllReduce`).

Every layer ends in a TP all-reduce of its bf16 [rows, hidden] partial, 53 per
step. On a decode step (at most `max_num_seqs` and `MAX_ROWS` rows, where an
all-reduce is bound by latency, not bytes) it runs as one Pallas call of the
two-shot all-reduce in `kernels/experimental/moe_tp_decode/all_reduce.py`: a
reduce-scatter and an all-gather, each one round of direct copies between the
ranks, with an f32 sum of the ranks' chunks in mesh order. Every rank ends with
the same values; the f32 sum rounds differently from psum (not bit-identical).
Hidden is zero-padded to whole lane tiles per rank (2688 -> 3072 at TP8) around
the call. Larger steps keep vLLM's all-reduce, except on the buckets whose
residual stream is split by token (`sequence_parallel`): there the partial
passes through unreduced (`_build_partial_op`) and the next layer's norm
reduce-scatters it. The MoE layers that
hold the decode copy of the routed experts run the same all-reduce inside their
expert kernel (`decode_experts.arm_layer_all_reduce`, armed at the end of
`setup`, as is `sequence_parallel`).

`setup` builds the call for each row count and runs it once on inputs whose
sums are exact, on every rank: a wrong mesh or rank hangs the kernel's barrier
(the process then dumps its stacks and exits) or fails the check.
"""

import faulthandler
import functools
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas

from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_mesh_index, get_ep_group
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce as two_shot
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
    decode_experts,
    sequence_parallel,
)

logger = init_logger(__name__)

SELFTEST_TIMEOUT_S = 300
# Largest row count that runs the kernel; larger steps keep vLLM's psum.
MAX_ROWS = 64

# One jax_op per configuration for the process, so a second load reuses it.
_OPS: dict[tuple, Any] = {}


def padded_width(hidden: int, n: int, lanes: int = 128) -> int:
    """`hidden` rounded up to n chunks of whole lane tiles."""
    step = n * lanes
    return -(-hidden // step) * step


def _get_op(mesh, n: int, hidden: int, max_rows: int, tile: int):
    """torch op (x [rows, hidden] bf16, rank [1, 1] int32) -> x all-reduced
    over the mesh. vLLM traces the token count as dynamic and every bucket
    calls this op, so its graph inputs are the same in every trace; the count
    is concrete when the op lowers, which picks the kernel or a psum."""
    key = (mesh, n, hidden, max_rows, tile)
    op = _OPS.get(key)
    if op is None:
        op = _OPS[key] = _build_op(mesh, n, hidden, max_rows, tile)
    return op


def takes_kernel(rows: int, max_rows: int, tile: int) -> bool:
    """Whether a step of `rows` rows all-reduces with the two-shot kernel."""
    return rows <= max_rows and rows % tile == 0


def reduce_rows(x, rank, *, axis: str, n: int, hidden: int, max_rows: int, tile: int):
    """x [rows, hidden] summed over mesh `axis`, inside shard_map: the
    two-shot kernel for the row counts it takes, else psum."""
    m = x.shape[0]
    if not takes_kernel(m, max_rows, tile):
        return lax.psum(x, axis)
    width = padded_width(hidden, n)
    spec = two_shot.make_spec(n, m, width)
    meta = jnp.stack([jnp.int32(m), rank.reshape(())]).astype(jnp.int32)
    padded = jnp.pad(x, ((0, 0), (0, width - hidden)))
    return two_shot.standalone(spec)(meta, padded)[:, :hidden]


def _build_op(mesh, n: int, hidden: int, max_rows: int, tile: int):
    axis = mesh.axis_names[0]
    specs = (P(axis), P(axis))
    body = functools.partial(
        reduce_rows, axis=axis, n=n, hidden=hidden, max_rows=max_rows, tile=tile
    )
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    op = pallas.jax_op(
        f"pallas::nemotron_h_all_reduce_h{hidden}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    return op


def _build_partial_op(mesh, hidden: int):
    """torch op (x, rank) -> x, unreduced. Taking the all-reduce's operands
    keeps every bucket's trace lifting the same graph inputs in the same
    order, which `shape_variants` needs to hand buckets between traces."""
    axis = mesh.axis_names[0]
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        lambda x, rank: x,
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    op = pallas.jax_op(
        f"pallas::nemotron_h_all_reduce_partial_h{hidden}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    return op


def _get_partial_op(mesh, hidden: int):
    key = ("partial", mesh, hidden)
    op = _OPS.get(key)
    if op is None:
        op = _OPS[key] = _build_partial_op(mesh, hidden)
    return op


def _gather(group, obj) -> list:
    seen = [None] * group.world_size
    torch.distributed.all_gather_object(seen, obj, group=group.cpu_group)
    return seen


class DecodeAllReduce:
    def __init__(self) -> None:
        self.mesh: Any = None
        self.n = 0
        self.max_rows = 0
        self.hidden = 0
        self.width = 0
        self.tile = 0
        self._op: Any = None
        self._partial_op: Any = None
        self.rank: torch.Tensor | None = None
        self._failed: list[tuple[int, int, int]] = []

    def setup(self, model, vllm_config, device) -> Sequence[int] | None:
        from vllm.distributed.parallel_state import get_tp_group

        sequence_parallel.disarm()
        tp = get_tp_group()
        ep = get_ep_group()
        # The kernel addresses peers on the EP mesh, which must be the TP group.
        if (
            tp.world_size <= 1
            or ep is None
            or tuple(ep.ranks) != tuple(tp.ranks)
            or tp.world_size != torch.distributed.get_world_size()
        ):
            return None
        n = self.n = tp.world_size
        mesh = self.mesh = build_ep_mesh()
        mesh_index = ep_mesh_index()
        indices = sorted(_gather(tp, mesh_index))
        if indices != list(range(n)):
            raise RuntimeError(f"EP mesh indices {indices} are not 0..{n - 1}")

        self.hidden = vllm_config.model_config.hf_config.hidden_size
        self.width = padded_width(self.hidden, n)
        self.rank = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
        self.tile = two_shot.make_spec(n, 16, self.width).tile_rows
        self.max_rows = min(vllm_config.scheduler_config.max_num_seqs, MAX_ROWS)
        self.max_rows -= self.max_rows % self.tile
        if self.max_rows < self.tile:
            return None
        self._op = _get_op(mesh, n, self.hidden, self.max_rows, self.tile)
        for m in range(self.tile, self.max_rows + 1, self.tile):
            self._selftest(two_shot.make_spec(n, m, self.width), mesh_index, device)
        failed = [s for s in _gather(tp, self._failed) if s]
        if failed:
            raise RuntimeError(f"decode all-reduce self-test failed: {failed}")
        logger.info(
            "NemotronH decode all-reduce: two-shot Pallas for row counts %d..%d "
            "(multiples of %d), hidden %d padded to %d, mesh index %d",
            self.tile,
            self.max_rows,
            self.tile,
            self.hidden,
            self.width,
            mesh_index,
        )
        # Every rank gets here or raised above, so all of them arm the same
        # layers: the MoE layers' kernels then run this all-reduce themselves.
        armed = decode_experts.arm_layer_all_reduce(model, self)
        self._partial_op = _get_partial_op(mesh, self.hidden)
        sequence_parallel.arm(
            self,
            model,
            vllm_config,
            mesh,
            n,
            moe_layers_partial=armed == decode_experts.count_moe_layers(model),
        )
        if armed and sequence_parallel.is_armed():
            layers, owner = decode_experts.arm_split_dense(model, self)
            sequence_parallel.arm_split(
                layers,
                owner,
                mesh,
                decode_experts.split_operands,
                decode_experts.split_forward,
            )
        return tuple(tp.ranks)

    def _selftest(self, spec, mesh_index: int, device) -> None:
        # The kernel's exact-sum inputs, cut to hidden: a chunk summed into
        # the wrong columns (a wrong rank) changes the sum.
        x = two_shot.selftest_inputs(spec)[..., : self.hidden]
        mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
        faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
        try:
            out = self._op(mine, self.rank)
            out = out.to(torch.float32).cpu().numpy()
        finally:
            faulthandler.cancel_dump_traceback_later()
        if not np.array_equal(out, x.sum(0)):
            self._failed.append((mesh_index, spec.m, self.hidden))

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        # Every bucket takes an op with the same operands: `_op`, or on a split
        # residual stream's bucket (a token-count guard) `_partial_op`.
        if not (
            x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == self.hidden
        ):
            return None
        if sequence_parallel.shards_rows(x.shape[0]):
            return self._partial_op(x, self.rank)
        return self._op(x, self.rank)
