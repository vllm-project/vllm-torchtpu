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
"""The model's tensor-parallel all-reduce (`tpu_communicator.ModelAllReduce`).

Decode-sized activations (the embedding, attention-output and MoE-output
all-reduces of a decode step) run the direct Pallas all-reduce
(`../kernels/direct_all_reduce.py`); larger ones keep vLLM's all-reduce.

The attention-output and MoE-output all-reduces of a decode step also run the
short conv that follows them (and the layer's residual sum) on each device's
reduced piece of columns before the gather (`PieceConvOps`,
`../kernels/piece_conv.py`). Each device then keeps the conv state of its
piece's columns only; a step that convolves those streams over all columns
first sums the devices' owned columns back into every pool
(`conv_state.Inkling2ConvState.sync_pieces`).

The op runs on the EP mesh (`distributed/ep_mesh.py`), so it is installed
only where the TP group is the EP group and spans the world, as in the TP16
+ EP16 plan. The kernel is correct for any mesh order and fastest when mesh
indices 2c and 2c + 1 are one chip's cores, which ascending device ids give.
"""

import functools
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::inkling2_direct_all_reduce"
PIECE_CONV_OP_NAME = "pallas::inkling2_direct_all_reduce_piece_conv"
# Largest row count served by the kernel (the decode buckets); prefill chunks
# stay on XLA's all-reduce.
MAX_ROWS = 32
# The kernel's bf16 row tile.
_ROW_TILE = 16


def _unsupported_reason(vllm_config: VllmConfig) -> str | None:
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    if vllm_config.speculative_config is not None:
        return "a draft model is configured"
    tp = get_tp_group()
    if int(tp.world_size) == 1:
        return "tensor parallelism is off"
    ep = get_ep_group()
    if ep is None or list(ep.ranks) != list(tp.ranks):
        return "the TP group is not the EP group"
    if int(tp.world_size) != int(dist.get_world_size()):
        return "the TP group does not span the torch.distributed world"
    return None


def _mesh_reason(mesh: Any) -> str | None:
    ids = [int(d.id) for d in mesh.devices.flat]
    if ids != sorted(ids):
        return f"the EP mesh is not in ascending device id: {ids}"
    return None


# torch registers an op name once per process, so a process builds one op
# (setup() runs per load_model, always over the same EP mesh).
@functools.cache
def _build_op(mesh: Any, axis_name: str) -> Any:
    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from ..kernels.direct_all_reduce import direct_all_reduce_local

    num_devices = int(mesh.devices.size)
    spec = P(axis_name, None)

    def all_reduce(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda part: direct_all_reduce_local(
                part, axis_name=axis_name, num_devices=num_devices
            ),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )(x)

    op = pallas.jax_op(
        OP_NAME,
        all_reduce,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: torch.empty_like(x))
    return op


def eligible(x: torch.Tensor, num_devices: int) -> bool:
    """Whether the kernel serves `x`; decided from its shape and dtype only,
    so every rank and every trace of a bucket decides alike."""
    return x.dim() == 2 and _serves(x.shape[0], int(x.shape[1]), x.dtype, num_devices)


def _serves(num_tokens: Any, hidden: int, dtype: torch.dtype, num_devices: int) -> bool:
    """`eligible` of a [num_tokens, hidden] tensor; ``num_tokens`` may be
    symbolic (it is only compared)."""
    from ..kernels.direct_all_reduce import supports

    return (
        shape_variants.can_branch_on_token_count()
        and dtype == torch.bfloat16
        and num_tokens % _ROW_TILE == 0
        and num_tokens <= MAX_ROWS
        and supports(num_devices, MAX_ROWS, hidden)
    )


class PieceConvOps(NamedTuple):
    """The all-reduces that convolve their reduced piece
    (``kernels/piece_conv.py:PieceConv``), as torch ops of ``(partial, taps,
    piece rows, state_indices, query_start_loc, request_distribution,
    seq_lens, *residual terms)`` returning ``(result, new piece rows)``:
    ``attention`` with no residual term, ``mlp[n]`` with ``n`` of them.
    ``mlp_combine[(n, groups)]`` is ``mlp[n]`` of the ring one-hot MoE of
    ``groups`` EP groups, combined inside the all-reduce: it takes the
    combine's operands ``(combine, computed, rows)`` in place of the partial
    (``kernels/moe_ring_placement.py:OnehotCombinePrologue``). Each device's
    piece of the ``hidden`` columns is ``width`` columns from ``column`` and
    owns columns ``[column, owned_end)``."""

    attention: Any
    mlp: dict[int, Any]
    mlp_combine: dict[tuple[int, int], Any]
    hidden: int
    width: int
    column: int
    owned_end: int
    num_devices: int


class Inkling2AllReduce:
    """Implements `tpu_communicator.ModelAllReduce` for the TP group."""

    def __init__(self) -> None:
        self._op: Any = None
        self._num_devices = 0
        self.piece_convs: PieceConvOps | None = None

    def setup(
        self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
    ) -> Sequence[int] | None:
        from vllm.distributed.parallel_state import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh

        reason = _unsupported_reason(vllm_config)
        mesh = None
        if reason is None:
            mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
            assert mesh is not None
            reason = _mesh_reason(mesh)
        if reason is not None:
            logger.warning_once("Inkling2 keeps vLLM's all-reduce: %s.", reason)
            return None
        self._op = _build_op(mesh, EP_AXIS_NAME)
        self._num_devices = int(mesh.devices.size)
        # model.py imports this module.
        from vllm_torchtpu.models.inkling2_mini.model import (
            Inkling2LoopModel,
            Inkling2MoE,
        )

        groups = {
            g
            for module in model.modules()
            if isinstance(module, Inkling2MoE)
            and (g := module.ring_groups()) is not None
        }
        self.piece_convs = _piece_convs(mesh, EP_AXIS_NAME, vllm_config, groups)
        for module in model.modules():
            if isinstance(module, Inkling2LoopModel):
                module.set_piece_layout(self.piece_convs)
        logger.info_once(
            "Inkling2 all-reduces of up to %d rows run the direct Pallas "
            "all-reduce over %d devices.",
            MAX_ROWS,
            self._num_devices,
        )
        return tuple(int(r) for r in get_tp_group().ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        if not eligible(x, self._num_devices):
            return None
        return self._op(x)


def piece_conv_ops(
    num_tokens: Any, dtype: torch.dtype, num_slots: int, kernel_size: int
) -> PieceConvOps | None:
    """The piece-conv all-reduces when they serve a [num_tokens, hidden]
    partial whose conv state has ``num_slots`` slots, else None; decided
    from shapes only (``num_tokens`` may be symbolic)."""
    ops = piece_convs_for(num_slots, kernel_size)
    if ops is None or not _serves(num_tokens, ops.hidden, dtype, ops.num_devices):
        return None
    return ops


def piece_convs_for(num_slots: int, kernel_size: int) -> PieceConvOps | None:
    """The installed piece-conv all-reduces if their VMEM at ``num_slots``
    state slots fits: a pool of that many slots then holds, on every rank,
    only its pieces' conv state of the streams they convolve."""
    from ..kernels import direct_all_reduce, piece_conv

    impl = _installed()
    ops = None if impl is None else impl.piece_convs
    if ops is None:
        return None
    widest = piece_conv.PieceConv(kernel_size, num_slots, residual=2)
    call = direct_all_reduce.vmem_bytes(ops.num_devices, MAX_ROWS, ops.hidden, 2)
    return ops if widest.fits(MAX_ROWS, ops.width, ops.hidden, call) else None


def mlp_combine_op(
    ops: PieceConvOps,
    residual: int,
    groups: int | None,
    top_k: int,
    num_slots: int,
    kernel_size: int,
) -> Any:
    """``ops.mlp_combine[(residual, groups)]`` if its VMEM at the widest
    decode bucket, with the prologue's copy of its ``top_k`` routes per row,
    fits the piece convs' budget (as ``piece_convs_for``), else None."""
    from vllm_torchtpu.kernels.moe_ring_placement import OnehotCombinePrologue

    from ..kernels import direct_all_reduce, piece_conv

    if groups is None:
        return None
    op = ops.mlp_combine.get((residual, groups))
    if op is None:
        return None
    prologue = OnehotCombinePrologue(
        MAX_ROWS, MAX_ROWS * top_k, ops.hidden, groups, "bfloat16"
    )
    call = direct_all_reduce.vmem_bytes(
        ops.num_devices, MAX_ROWS, ops.hidden, 2, prologue=prologue
    )
    conv = piece_conv.PieceConv(kernel_size, num_slots, residual)
    return op if conv.fits(MAX_ROWS, ops.width, ops.hidden, call) else None


def _installed() -> Inkling2AllReduce | None:
    from vllm_torchtpu.distributed.tpu_communicator import installed_model_all_reduce

    impl = installed_model_all_reduce()
    return impl if isinstance(impl, Inkling2AllReduce) else None


def _piece_convs(
    mesh: Any, axis_name: str, vllm_config: VllmConfig, groups: set[int]
) -> PieceConvOps:
    from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index

    from ..kernels import direct_all_reduce

    num_devices = int(mesh.devices.size)
    hidden = int(vllm_config.model_config.get_hidden_size())
    index = ep_mesh_index()
    assert index is not None
    column, owned_end = direct_all_reduce.piece_columns(index, num_devices, hidden)
    return PieceConvOps(
        _build_piece_conv_op(mesh, axis_name, 0),
        {n: _build_piece_conv_op(mesh, axis_name, n) for n in (1, 2)},
        {
            (n, g): _build_piece_conv_op(mesh, axis_name, n, combine_groups=g)
            for n in (1, 2)
            for g in sorted(groups)
        },
        hidden,
        direct_all_reduce.piece_width(num_devices, hidden),
        column,
        owned_end,
        num_devices,
    )


@functools.cache
def _build_piece_conv_op(
    mesh: Any, axis_name: str, residual: int, combine_groups: int | None = None
) -> Any:
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels import moe_ring_placement

    from ..kernels import direct_all_reduce, piece_conv

    num_devices = int(mesh.devices.size)
    shard, same = P(axis_name), P()
    # Per rank: its partial (or the combine's operands), piece rows and
    # residual terms; the taps and the step's conv metadata are the same on
    # every rank.
    leading = (shard,) if combine_groups is None else (shard,) * 3
    in_specs = leading + (same, shard, same, same, same, same) + (shard,) * residual
    out_specs = (shard, shard)

    def local(*args):
        n = len(leading)
        inputs, (taps, rows), metadata = args[:n], args[n : n + 2], args[n + 2 : n + 6]
        residuals = args[n + 6 :]
        conv = piece_conv.PieceConv(
            kernel_size=taps.shape[0], num_slots=rows.shape[1], residual=residual
        )
        operands = (taps, rows, *piece_conv.metadata_rows(*metadata), *residuals)
        common = dict(axis_name=axis_name, num_devices=num_devices)
        if combine_groups is None:
            return direct_all_reduce.direct_all_reduce_epilogue(
                *inputs, conv, *operands, **common
            )
        combine, computed, gmm_rows = inputs
        prologue = moe_ring_placement.OnehotCombinePrologue(
            tokens=combine.shape[0],
            routes=combine.shape[1],
            hidden=gmm_rows.shape[1],
            num_groups=combine_groups,
            dtype=jnp.dtype(gmm_rows.dtype),
        )
        return direct_all_reduce.direct_all_reduce_prologue_epilogue(
            prologue,
            prologue.operands(combine, computed, gmm_rows),
            conv,
            *operands,
            **common,
        )

    def run(*args: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )(*args)

    # torch infers the op's schema from the signature: no varargs.
    if combine_groups is not None and residual == 1:

        def fn(
            combine: jax.Array,
            computed: jax.Array,
            gmm_rows: jax.Array,
            taps: jax.Array,
            rows: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            seq_lens: jax.Array,
            first: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
            return run(combine, computed, gmm_rows, taps, rows, *metadata, first)

    elif combine_groups is not None:
        assert residual == 2

        def fn(
            combine: jax.Array,
            computed: jax.Array,
            gmm_rows: jax.Array,
            taps: jax.Array,
            rows: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            seq_lens: jax.Array,
            first: jax.Array,
            second: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
            return run(
                combine, computed, gmm_rows, taps, rows, *metadata, first, second
            )

    elif residual == 0:

        def fn(
            x: jax.Array,
            taps: jax.Array,
            rows: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            seq_lens: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
            return run(x, taps, rows, *metadata)

    elif residual == 1:

        def fn(
            x: jax.Array,
            taps: jax.Array,
            rows: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            seq_lens: jax.Array,
            first: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
            return run(x, taps, rows, *metadata, first)

    else:
        assert residual == 2

        def fn(
            x: jax.Array,
            taps: jax.Array,
            rows: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            seq_lens: jax.Array,
            first: jax.Array,
            second: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
            return run(x, taps, rows, *metadata, first, second)

    name = f"{PIECE_CONV_OP_NAME}_{residual}"
    if combine_groups is not None:
        name += f"_combine_{combine_groups}"
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )

    def fake(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if combine_groups is None:
            x, rows = args[0], args[2]
        else:
            combine, gmm_rows, rows = args[0], args[2], args[4]
            x = gmm_rows.new_empty((combine.shape[0], gmm_rows.shape[1]))
        return torch.empty_like(x), torch.empty_like(rows)

    op.register_fake(fake)
    return op
