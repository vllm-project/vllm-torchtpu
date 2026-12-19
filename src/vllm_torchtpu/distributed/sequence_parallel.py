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
"""Sequence parallelism over the TP group with replicated TP weight shards.

`replace_linears` puts a `SequenceParallelLinear` in place of every TP linear
of a module. Each keeps its TP linear and gathers, once at load, a replica of
the other ranks' shards. Outside `RowExchange.run` it is the TP linear. Inside,
each rank holds 1/tp of the rows and every projection uses every rank's
shard, so no all-reduce runs: attention's column projection yields every head
group of the rank's rows, one all-to-all (`rows_to_heads`) turns that into the
rank's head group of all rows, a TP attention input, and attention's row
projection takes the output back to the rows' owners with another
(`heads_to_rows`). The caller picks per forward, so one model serves both.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch
from torch import nn

from vllm_torchtpu.distributed.collectives import all_to_all
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.layers.linear import LinearBase

T = TypeVar("T")


class RowExchange(nn.Module):
    """The all-to-alls between this rank's rows and its head group, and the
    switch that puts the linears built on it on rows."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        from vllm.distributed import get_tp_group

        self.group = get_tp_group()
        self.world = self.group.world_size
        rank = self.group.rank_in_group
        self.others = [r for r in range(self.world) if r != rank]
        self.active = False

        def index(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device=device)

        # Device tensors, not Python ints: every rank must compile the same
        # program, or torch_tpu pairs their collectives wrongly.
        self.register_buffer("rank", index([rank]), persistent=False)
        self.register_buffer("others_index", index(self.others), persistent=False)
        # Where rank d's block sits in [own, *others].
        send_order = [
            0 if d == rank else 1 + self.others.index(d) for d in range(self.world)
        ]
        self.register_buffer("send_order", index(send_order), persistent=False)

    def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """`fn` with this exchange's linears on this rank's rows. The switch
        is set and reset inside the traced code, so each trace bakes in the
        side its caller picked."""
        self.active = True
        try:
            return fn(*args, **kwargs)
        finally:
            self.active = False

    def rows_to_heads(self, blocks: torch.Tensor) -> torch.Tensor:
        """Every head group of this rank's rows, [tp, rows, ...] in rank order
        -> this rank's head group of all rows."""
        return all_to_all(blocks, self.group).flatten(0, 1)

    def heads_to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's head group of all rows -> every head group of this
        rank's rows, [tp, rows, ...] in rank order."""
        return all_to_all(x.unflatten(0, (self.world, -1)), self.group)


def in_out(linear: nn.Module) -> torch.Tensor:
    """A linear's own weight shard as [in, out]; the TPU linear method keeps
    most weights flipped that way."""
    weight = cast(torch.Tensor, linear.weight)
    return weight if getattr(linear, WEIGHT_FLIPPED_ATTR, False) else weight.t()


def _bias(linear: nn.Module) -> torch.Tensor | None:
    return cast("torch.Tensor | None", linear.bias)


def _project(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    # The bias goes into the matmul, as the TPU linear method adds it, so the
    # product rounds once.
    flat = x.flatten(0, -2)
    y = flat @ weight if bias is None else torch.addmm(bias, flat, weight)
    return y.view(*x.shape[:-1], -1)


def _product_f32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    y = torch.mm(x.flatten(0, -2), weight, out_dtype=torch.float32)
    return y.view(*x.shape[:-1], -1)


class SequenceParallelLinear(nn.Module):
    """A TP linear that, while its exchange runs, projects this rank's rows
    with its own shard and the others' (`rest`, gathered at load).

    On rows, a column projection with `heads` (attention's) hands each rank
    its block of every rank's rows, the TP layout; without, it returns the
    ranks' output blocks as [..., tp, out], own first, so the elementwise op
    after it (SiluAndMul's gate and up halves) works per block as in TP, and
    the row projection reads that layout. A row projection with `heads`
    first takes attention's output back to the rows' owners.
    """

    def __init__(
        self, linear: "LinearBase", exchange: RowExchange, heads: bool
    ) -> None:
        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )

        super().__init__()
        if not isinstance(linear.quant_method, UnquantizedLinearMethod):
            raise ValueError(
                f"Sequence parallelism supports unquantized linears, not "
                f"{linear.prefix}."
            )
        if linear.skip_bias_add:
            raise ValueError(f"{linear.prefix}: skip_bias_add is not supported.")
        # The projections assume a shard per exchange rank and the TP layout
        # on both sides: sharded input to a row linear, sharded output from a
        # column one, a whole sum out of a row one.
        if isinstance(linear, ColumnParallelLinear):
            tp_layout = not linear.gather_output
        elif isinstance(linear, RowParallelLinear):
            tp_layout = linear.input_is_parallel and linear.reduce_results
        else:
            raise ValueError(f"{linear.prefix} is not a TP-parallel linear.")
        if not tp_layout:
            raise ValueError(
                f"{linear.prefix}: gather_output, input_is_parallel=False and "
                "reduce_results=False are not supported."
            )
        if linear.tp_size != exchange.world:
            raise ValueError(
                f"{linear.prefix} is split over {linear.tp_size} ranks (disable_tp "
                f"or its own tp_size), not the exchange's {exchange.world}."
            )
        self.column = isinstance(linear, ColumnParallelLinear)
        self.linear, self.exchange, self.heads = linear, exchange, heads

        def others(shard: torch.Tensor) -> torch.Tensor:
            every = tensor_model_parallel_all_gather(shard.contiguous()[None], dim=0)
            return every[exchange.others]

        rest = others(in_out(linear).data)
        bias = _bias(linear)
        if self.column:
            rest = rest.transpose(0, 1).flatten(1)  # [in, (tp - 1) * out]
            if bias is not None:
                bias = others(bias.data).flatten()
        else:
            rest = rest.flatten(0, 1)  # [(tp - 1) * in, out]
            bias = None  # A row-parallel bias is whole: the own product adds it.
        # Buffers of the shape the projections read, not views of the gather,
        # which torch_tpu would copy before every forward. Materialized here,
        # so each gather is freed before the next and the KV budget counts the
        # replicas.
        rest = fresh_buffer(rest)
        bias = None if bias is None else fresh_buffer(bias)
        if rest.device.type == "tpu":
            synchronize_tensors([t for t in (rest, bias) if t is not None])
        self.register_buffer("rest", rest, persistent=False)
        self.register_buffer("rest_bias", bias, persistent=False)

    def forward(self, x: torch.Tensor) -> Any:
        if not self.exchange.active:
            return self.linear(x)
        y = self._column(x) if self.column else self._row(x)
        return (y, None) if self.linear.return_bias else y

    def _column(self, x: torch.Tensor) -> torch.Tensor:
        own = _project(x, in_out(self.linear), _bias(self.linear))
        rest = _project(x, self.rest, self.rest_bias)
        blocks = torch.cat(  # [..., tp, out], own first
            [own.unsqueeze(-2), rest.unflatten(-1, (-1, own.shape[-1]))], -2
        )
        if self.heads:
            order = self.exchange.send_order
            return self.exchange.rows_to_heads(
                blocks.index_select(-2, order).movedim(-2, 0)
            )
        return blocks

    def _row(self, x: torch.Tensor) -> torch.Tensor:
        weight = in_out(self.linear)
        if self.heads:
            exchange = self.exchange
            blocks = exchange.heads_to_rows(x)
            own = blocks.index_select(0, exchange.rank)[0]
            rest = blocks.index_select(0, exchange.others_index)
            rest = rest.movedim(0, -2).flatten(-2)
        else:
            own, rest = x[..., 0, :], x[..., 1:, :].flatten(-2)
        # Both products and the bias summed in fp32 and rounded once, as one
        # matmul over the full K; a bf16 sum would round the own product on
        # its own (+46% error against fp64 on v7x).
        y = _product_f32(own, weight) + _product_f32(rest, self.rest)
        bias = _bias(self.linear)
        return (y if bias is None else y + bias).to(x.dtype)


def guard_weight_update(model: nn.Module) -> None:
    """Raise while `model` holds sequence-parallel linears: an in-place weight
    update would leave their replicas of the other ranks' shards stale."""
    if any(isinstance(m, SequenceParallelLinear) for m in model.modules()):
        raise NotImplementedError(
            "Sequence parallelism replicates weight shards at load; an in-place "
            "weight update would leave the replicas stale."
        )


def replace_linears(root: nn.Module, attention: type[nn.Module]) -> RowExchange:
    """Put a `SequenceParallelLinear` in place of every TP linear under
    `root`, those of `attention` modules exchanging rows for head groups, and
    return the exchange they share."""
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )

    exchange = RowExchange(next(root.parameters()).device)
    for module in list(root.modules()):
        for name, child in module.named_children():
            if isinstance(child, (ColumnParallelLinear, RowParallelLinear)):
                heads = isinstance(module, attention)
                setattr(module, name, SequenceParallelLinear(child, exchange, heads))
    return exchange
