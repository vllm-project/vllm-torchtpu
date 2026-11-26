# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU_PREFILL_SEQ_PARALLEL: the residual stream of a prefill step split by
tokens across the TP cores, for DeepSeek-V3.2-style models (GLM-5.2).

Today every TP core holds every token of the residual stream: o_proj ends in an
all-reduce, the fused MoE prefill kernel ends in a reduce-scatter and an
all-gather, and each core then runs the add + RMSNorm, the q / kv latent
projection (``fused_qkv_a_proj``) and the indexer key projection
(``wk_weights_proj``) on all tokens, though they work on each token alone and
their weights are replicated.

In a bucket of at least TPU_PREFILL_SEQ_PARALLEL_MIN_TOKENS tokens, from the
first MoE layer on, each core keeps only its rows: its block of each combine
chunk of the MoE kernel's reduce-scatter (``fused_moe_prefill_kernel_v2.
own_rows``), so the MoE output needs no reordering. Per layer:

- the add + RMSNorm and both projections run on the core's rows, and their
  outputs (2,784 columns on GLM-5.2) are all-gathered for attention and the
  indexer;
- o_proj runs without its reduction, and a reduce-scatter leaves the core its
  rows of the sum;
- the post-attention add + RMSNorm runs on the core's rows; the MoE op routes
  and quantizes them, all-gathers the fp8 rows, scales and routes, and drops
  the all-gather after its reduce-scatter (moe_tp_decode._split_body). On an
  expert-parallel layer (TPU_PREFILL_SEQ_PARALLEL_EP) the op routes the rows,
  all-gathers them and their routes, runs the layer's experts on every row
  and reduce-scatters the sum (moe_tp_decode._ep_split_body).

The final norm's output is all-gathered once for the LM head and the drafter.
The layers before the first MoE layer, smaller buckets and the drafter keep
today's path. Every sum adds the same terms; o_proj's reduce-scatter and the
norms' kernel (fewer rows per core) may round in another order.

Under pipeline parallelism each stage splits its own layers over its TP group
(the MoE op's mesh is the stage's), from the model's first MoE layer, which
must be on the first stage. A stage before the last hands the next one its
rows of hidden states and residual, [tokens / TP, hidden], TP rank i to TP
rank i of the next stage (only those rows travel; the next stage reads them
from the top of [tokens, hidden] intermediate tensors, the shape its traced
graph expects); that stage starts split, and the last stage
gathers the final norm's output. Every stage takes the same decision for a
bucket (`applies`), and `arm` turns the split off on every stage unless
all of them armed it alike.

With TPU_PREFILL_ROTATED_COLLECTIVES on a 2x2x2 slice of 2-core chips, or
on a pipeline stage's 2x2 plane of one (its 8-core MoE mesh), o_proj's
reduce-scatter and the latents' all-gather run as rotated
halving-doubling (kernels/experimental/rotated_collectives.py), one kernel per
combine chunk, over the same rows; the final norm's all-gather keeps XLA's.

``maybe_patch_deepseek_v2`` installs the model forward at platform activation;
it runs today's forward until ``arm`` (end of TPUModelRunner.load_model, after
moe_tp_decode and its prequant pairing) has checked the model and given it a
``TokenSplit``.
"""

from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental import rotated_collectives
from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
    gather_rows,
    own_rows,
    rotated_gather_rows,
    rotated_scatter_rows,
    scatter_rows,
    token_chunks,
)
from vllm_torchtpu.layers.adapter import small_all_reduce_op
from vllm_torchtpu.layers.adapter.linear_common import PrequantSlot
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

TOKEN_SPLIT_ATTR = "_tpu_token_split"


def token_fn(mesh, kind: str):
    """The JAX function of `kind` ("own", "gather" or "scatter") over the MoE
    op's mesh, its operands' partition specs and its output row count, so the
    split follows the MoE kernel's reduce-scatter exactly. "own" takes the
    core's mesh index as data, an int32 [1, 1] per core (moe_tp_decode's rank
    operand): `lax.axis_index` lowers to a partition-id, which XLA's SPMD
    partitioner refuses in the model's whole-graph compile."""
    axis = mesh.axis_names[0]
    ranks = int(mesh.size)
    local, rows, specs = {
        "own": (
            lambda x, rank: own_rows(x, rank.reshape(()), ranks),
            lambda n: n // ranks,
            (P(axis), P(axis)),
        ),
        "gather": (lambda x: gather_rows(x, axis), lambda n: n * ranks, (P(axis),)),
        "scatter": (
            lambda x: scatter_rows(x, axis),
            lambda n: n // ranks,
            (P(axis),),
        ),
    }[kind]
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    def fn(*args: jax.Array) -> jax.Array:
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    return fn, specs, rows


def rotated_fn(mesh, kind: str, places):
    """The JAX function of the rotated `kind` ("scatter" or "gather") over the
    MoE op's mesh: (x, rank) with the core's mesh index as data, one kernel
    per combine chunk, the rows `scatter_rows` and `gather_rows` give. A shape
    the kernel does not take keeps XLA's collective."""
    axis = mesh.axis_names[0]
    ranks = int(mesh.size)
    table = rotated_collectives.peer_table(
        places, "reduce_scatter" if kind == "scatter" else "all_gather"
    )

    def scatter(x, rank):
        return rotated_scatter_rows(x, rank, table, axis)

    def gather(x, rank):
        return rotated_gather_rows(x, rank, table, axis)

    local, rows = {
        "scatter": (scatter, lambda n: n // ranks),
        "gather": (gather, lambda n: n * ranks),
    }[kind]
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(
            *(
                jax.device_put(a, NamedSharding(mesh, s))
                for a, s in zip((x, rank), specs)
            )
        )

    return fn, specs, rows


def _bf16_parts(x):
    """x f32 [rows, 1] as 2 bf16 columns holding its high and low 16 bits."""
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    halves = [(bits >> 16).astype(jnp.uint16), (bits & 0xFFFF).astype(jnp.uint16)]
    return jnp.concatenate(
        [jax.lax.bitcast_convert_type(h, jnp.bfloat16) for h in halves], axis=1
    )


def _from_bf16_parts(parts):
    """The f32 column whose bits `_bf16_parts` split."""
    halves = jax.lax.bitcast_convert_type(parts, jnp.uint16).astype(jnp.uint32)
    bits = (halves[:, 0:1] << 16) | halves[:, 1:2]
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def quantized_gather_fn(mesh, places, projections: int = 1):
    """TPU_PREFILL_LATENT_GATHER_FP8: the JAX function (q, rest, w_q_1, w_s_1,
    ..., rank) over the MoE op's mesh -> every core's rows of
    (``xla_quantized_matmul(q, w_q_i, w_s_i)`` for each of the `projections`
    weights, rest). Each core quantizes its own rows of q (``quantize_tensor``
    works on each row alone), and one rotated all-gather per combine chunk
    moves the fp8 rows in their own type beside a bf16 block of rest and the
    fp32 row scales' bits in 2 bf16 columns. Several chunks are joined into one
    buffer before the projections, so each matmul reads its fp8 tiles as they
    are. A chunk whose rows are not whole fp8 tiles gathers q in bf16 and
    quantizes it after the gather, as today."""
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_prequantized_matmul,
        xla_quantized_matmul,
    )

    axis = mesh.axis_names[0]
    ranks = int(mesh.size)
    table = rotated_collectives.peer_table(places, "all_gather")

    def padded(columns, rows):
        used = sum(c.shape[1] for c in columns)
        pad = -used % rotated_collectives.LANES
        if pad:
            columns = [*columns, jnp.zeros((rows, pad), jnp.bfloat16)]
        return jnp.concatenate(columns, axis=1)

    def local(q, rest, *operands):
        weights, rank = list(zip(operands[:-1:2], operands[1:-1:2])), operands[-1]
        rows, width = q.shape
        rest_width = rest.shape[1]
        chunk = rows // token_chunks(rows * ranks)
        block_width = rest_width + 2 + (-(rest_width + 2) % rotated_collectives.LANES)
        cores = rotated_collectives.table_cores(table)
        if not (
            rotated_collectives.all_gather_supports(
                chunk, width, weights[0][0].dtype, cores
            )
            and rotated_collectives.all_gather_supports(chunk, block_width, cores=cores)
        ):
            block = rotated_gather_rows(padded([q, rest], rows), rank, table, axis)
            return (
                *(
                    xla_quantized_matmul(block[:, :width], w_q, w_s)
                    for w_q, w_s in weights
                ),
                block[:, width : width + rest_width],
            )
        q_q, q_scale = quantize_tensor(q, weights[0][0].dtype)
        block = padded([rest, _bf16_parts(q_scale)], rows)
        gathered_q, block = rotated_collectives.all_gather_many_chunks(
            (q_q, block), rank, jnp.asarray(table), axis=axis, chunk=chunk
        )
        scale = _from_bf16_parts(block[:, rest_width : rest_width + 2])
        if chunk < rows:
            gathered_q, scale = jax.lax.optimization_barrier((gathered_q, scale))
        return (
            *(
                xla_prequantized_matmul(gathered_q, scale, w_q, w_s, jnp.bfloat16)
                for w_q, w_s in weights
            ),
            block[:, :rest_width],
        )

    specs = (P(axis),) * (3 + 2 * projections)
    sharded = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=specs,
        out_specs=(P(axis),) * (projections + 1),
        check_vma=False,
    )

    def fn(*args: jax.Array) -> tuple[jax.Array, ...]:
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    return fn, specs, lambda n: n * ranks


def _quantized_gather_op(mesh, places, projections: int):
    """The torch op of `quantized_gather_fn(mesh, places, projections)`."""
    run, specs, rows = quantized_gather_fn(mesh, places, projections)
    axis = mesh.axis_names[0]

    # torch_tpu reads the operand types from these annotations; torch custom-op
    # schemas take no varargs, so each projection count has its own signature.
    if projections == 1:

        def fn(
            q: jax.Array,
            rest: jax.Array,
            w_q: jax.Array,
            w_s: jax.Array,
            rank: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return cast(tuple[jax.Array, jax.Array], run(q, rest, w_q, w_s, rank))

        name = "pallas::prefill_token_split_quantized_gather"
    else:
        assert projections == 2

        def fn(
            q: jax.Array,
            rest: jax.Array,
            w_q: jax.Array,
            w_s: jax.Array,
            w_q_2: jax.Array,
            w_s_2: jax.Array,
            rank: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return cast(
                tuple[jax.Array, jax.Array, jax.Array],
                run(q, rest, w_q, w_s, w_q_2, w_s_2, rank),
            )

        name = "pallas::prefill_token_split_quantized_gather_2"

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(axis),) * (projections + 1),
    )
    op.register_fake(
        lambda q, rest, *operands: (
            *(q.new_empty((rows(q.shape[0]), w_q.shape[1])) for w_q in operands[:-1:2]),
            rest.new_empty((rows(rest.shape[0]), rest.shape[1])),
        )
    )
    return op


def fused_projection_fn(mesh, places):
    """TPU_PREFILL_FUSED_OPROJ_RS: the JAX function (x, w_q, w_s, rank) over
    the MoE op's mesh -> this core's rows of the sum over the cores of the
    per-channel fp8 projection of x (``xla_quantized_matmul``), the projection
    computed block by block inside the rotated reduce-scatter, one kernel per
    combine chunk. A shape the kernel does not take runs today's projection
    and the rotated (or XLA's) reduce-scatter."""
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_quantized_matmul,
    )

    axis = mesh.axis_names[0]
    ranks = int(mesh.size)
    table = rotated_collectives.peer_table(places, "reduce_scatter")

    def local(x, w_q, w_s, rank):
        chunk = x.shape[0] // token_chunks(x.shape[0])
        if chunk < envs.TPU_PREFILL_FUSED_OPROJ_RS_MIN_ROWS or not (
            rotated_collectives.matmul_reduce_scatter_supports(
                chunk,
                x.shape[1],
                w_q.shape[1],
                w_q.dtype,
                rotated_collectives.table_cores(table),
            )
        ):
            partial = xla_quantized_matmul(x, w_q, w_s)
            return rotated_scatter_rows(partial, rank, table, axis)
        x_q, x_scale = quantize_tensor(x, w_q.dtype)
        return rotated_collectives.matmul_reduce_scatter_chunks(
            x_q, x_scale, w_q, w_s, rank, jnp.asarray(table), axis=axis, chunk=chunk
        )

    specs = (P(axis), P(axis), P(axis), P(axis))
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    def fn(x: jax.Array, w_q: jax.Array, w_s: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(
            *(
                jax.device_put(a, NamedSharding(mesh, s))
                for a, s in zip((x, w_q, w_s, rank), specs)
            )
        )

    return fn, specs, lambda n: n // ranks


def _fused_projection_op(mesh, places):
    """The torch op of `fused_projection_fn(mesh, places)`."""
    run, specs, rows = fused_projection_fn(mesh, places)
    axis = mesh.axis_names[0]

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, w_q: jax.Array, w_s: jax.Array, rank: jax.Array) -> jax.Array:
        return run(x, w_q, w_s, rank)

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::prefill_token_split_fused_projection_scatter",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda x, w_q, w_s, rank: x.new_empty((rows(x.shape[0]), w_q.shape[1]))
    )
    return op


def _fused_projection_weights(projection, x: torch.Tensor):
    """(w_q, w_s) of `projection` when its forward on x is
    ``xla_quantized_matmul(x, weight, weight_scale)``: a per-channel fp8
    weight in (k, n) layout, no bias, no activation prequantized upstream,
    bf16 rows. None otherwise."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        PREQUANT_ATTR,
        is_xla_fp8_projection,
    )

    if not is_xla_fp8_projection(projection):
        return None
    weight, scale = projection.weight, projection.weight_scale
    if (
        scale.shape[0] != weight.shape[1]
        or weight.shape[0] != x.shape[-1]
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or getattr(projection, PREQUANT_ATTR, None) is not None
    ):
        return None
    return weight, scale


def _rotated_op(mesh, kind: str, places):
    """The torch op of `rotated_fn(mesh, kind, places)`."""
    run, specs, rows = rotated_fn(mesh, kind, places)
    axis = mesh.axis_names[0]

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return run(x, rank)

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::prefill_token_split_rotated_{kind}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, rank: x.new_empty((rows(x.shape[0]), *x.shape[1:])))
    return op


def _token_op(mesh, kind: str):
    """The torch op of `token_fn(mesh, kind)`."""
    run, specs, rows = token_fn(mesh, kind)
    axis = mesh.axis_names[0]

    # torch_tpu reads the operand types from these annotations.
    def fn_own(x: jax.Array, rank: jax.Array) -> jax.Array:
        return run(x, rank)

    def fn(x: jax.Array) -> jax.Array:
        return run(x)

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::prefill_token_split_{kind}",
        fn_own if kind == "own" else fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, *rest: x.new_empty((rows(x.shape[0]), *x.shape[1:])))
    return op


class TokenSplit:
    """The split of a model's residual stream; holds no module."""

    # Pipeline parallelism: the stage's input arrives split (a stage after
    # the first) and its output leaves split (a stage before the last).
    input_split = False
    output_split = False

    def __init__(
        self,
        mesh,
        first_layer: int,
        edge: int,
        moe_slot: PrequantSlot,
        rank_path: str,
        places=None,
        input_split: bool = False,
        output_split: bool = False,
    ):
        """`rank_path`: the attribute path from the first split layer to the
        MoE stage that holds this core's index in `mesh` as int32 [1, 1] data
        (the MoE op's rank operand). The split reads the buffer through that
        path, so the graph lifts it under the name the MoE layer gives it and
        buckets with and without the split share their compiled pieces.
        `places` ((chip coords, core on chip) per mesh index) turns on the
        rotated reduce-scatter and all-gather; they read the core's index from
        small_all_reduce_op's rank buffer, which o_proj's path already lifts.
        `input_split` / `output_split`: see the class attributes."""
        self.ranks = int(mesh.size)
        self.input_split = input_split
        self.output_split = output_split
        self.rank_path = rank_path
        self.first_layer = first_layer
        self.edge = edge
        self.moe_slot = moe_slot
        self._own = _token_op(mesh, "own")
        self._gather = _token_op(mesh, "gather")
        self._scatter = _token_op(mesh, "scatter")
        self.rotated = places is not None
        if self.rotated:
            self._rotated_scatter = _rotated_op(mesh, "scatter", places)
            self._rotated_gather = _rotated_op(mesh, "gather", places)
        self.fused_projection = self.rotated and envs.TPU_PREFILL_FUSED_OPROJ_RS
        self.quantized_gather = self.rotated and envs.TPU_PREFILL_LATENT_GATHER_FP8
        if self.quantized_gather:
            self._quantized_gather = {
                n: _quantized_gather_op(mesh, places, n) for n in (1, 2)
            }
        if self.fused_projection:
            self._fused_projection = _fused_projection_op(mesh, places)

    def applies(self, tokens: int) -> bool:
        return tokens > self.edge and tokens % self.ranks == 0

    def uneven_buckets(self, buckets) -> list[int]:
        """The buckets the split would serve that do not divide into the MoE's
        chunk blocks over its cores (python ints; `applies` cannot ask
        this of a traced token count)."""
        return [
            n for n in buckets if self.applies(n) and n % (token_chunks(n) * self.ranks)
        ]

    def handoff_rows(self, tokens: int) -> int:
        """The hidden-state rows per core a pipeline hand-off of a `tokens`
        bucket carries: this core's rows when the bucket splits."""
        return tokens // self.ranks if self.applies(tokens) else tokens

    def rank_of(self, layer) -> torch.Tensor:
        stage = layer
        for name in self.rank_path.split("."):
            stage = getattr(stage, name)
        return stage._moe_tp_decode_rank

    def own_rows(self, x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        return self._own(x, rank)

    def gather(self, x: torch.Tensor, tokens: int) -> torch.Tensor:
        return self._gather(x).narrow(0, 0, tokens)

    def gather_columns(self, tokens: int, *parts: torch.Tensor):
        """Every core's rows of `parts`, side by side in one all-gather. The
        rotated all-gather moves whole 128-lane tiles: zero columns pad the
        block to a tile and are dropped after it."""
        widths = [part.shape[-1] for part in parts]
        if not self.rotated:
            gathered = self.gather(torch.cat(parts, dim=-1), tokens)
            return gathered.split(widths, dim=-1)
        pad = -sum(widths) % rotated_collectives.LANES
        if pad:
            parts = (*parts, parts[0].new_zeros((parts[0].shape[0], pad)))
        block = torch.cat(parts, dim=-1)
        gathered = self._rotated_gather(block, small_all_reduce_op._RANK)
        gathered = gathered.narrow(0, 0, tokens)
        return gathered.split([*widths, pad] if pad else widths, dim=-1)[: len(widths)]

    def gather_quantized_columns(
        self, tokens: int, projections, q: torch.Tensor, *parts
    ) -> tuple[torch.Tensor, ...]:
        """Every core's rows of (projection(q) for each per-channel fp8
        projection, *parts), in one all-gather that moves q as fp8 rows with
        an fp32 scale per row (``quantize_tensor``) beside the bf16 `parts`."""
        widths = [part.shape[-1] for part in parts]
        *projected, rest = self._quantized_gather[len(projections)](
            q,
            torch.cat(parts, dim=-1),
            *(w for p in projections for w in (p.weight, p.weight_scale)),
            small_all_reduce_op._RANK,
        )
        rest = rest.narrow(0, 0, tokens)
        return (
            *(p.narrow(0, 0, tokens) for p in projected),
            *rest.split(widths, dim=-1),
        )

    def project_reduce_scatter(self, x: torch.Tensor, projection) -> torch.Tensor:
        """This core's rows of the row-parallel `projection` of x, summed
        over the cores. `retain` lifts the buffers today's all-reduce lifts."""
        weights = None
        if self.fused_projection:
            weights = _fused_projection_weights(projection, x)
        if weights is not None:
            return self._fused_projection(
                small_all_reduce_op.retain(x), *weights, small_all_reduce_op._RANK
            )
        partial = projection.quant_method.apply(projection, x, None)
        if self.rotated:
            return self._rotated_scatter(
                small_all_reduce_op.retain(partial), small_all_reduce_op._RANK
            )
        return self._scatter(small_all_reduce_op.retain(partial))

    def moe(self, mlp, x: torch.Tensor) -> torch.Tensor:
        self.moe_slot.value = True
        return mlp(x)


def _layer_forward(layer, positions, hidden_states, residual, split: TokenSplit):
    """DeepseekV2DecoderLayer.forward on this core's rows (bf16, no llama-4
    scaling, a MoE layer)."""
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states = layer.self_attn.mla_attn(
        positions, hidden_states, None, token_split=split
    )
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    return split.moe(layer.mlp, hidden_states), residual


def split_model_forward(
    model, positions, hidden_states, split: TokenSplit, residual=None
):
    """DeepseekV2Model.forward's layers of this pipeline stage and, on the
    last stage, the final norm, with the residual stream split from
    `split.first_layer` on. `hidden_states` is the embedding, or this core's
    rows of the previous stage's output (`split.input_split`, with
    `residual`). A stage before the last returns its rows of hidden states
    and residual as IntermediateTensors."""
    from vllm_torchtpu.layers.adapter import rmsnorm

    tokens = positions.shape[0]
    torch._check(tokens % split.ranks == 0)
    with rmsnorm.norm_qkva_off():
        for index in range(model.start_layer, model.end_layer):
            layer = model.layers[index]
            if index < split.first_layer:
                hidden_states, residual = layer(
                    positions, hidden_states, residual, None
                )
                continue
            if index == split.first_layer and not split.input_split:
                rank = split.rank_of(layer)
                hidden_states = split.own_rows(hidden_states, rank)
                if residual is not None:
                    residual = split.own_rows(residual, rank)
            hidden_states, residual = _layer_forward(
                layer, positions, hidden_states, residual, split
            )
        if split.output_split:
            from vllm.sequence import IntermediateTensors

            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = model.norm(hidden_states, residual)
    return split.gather(hidden_states, tokens)


_UPSTREAM_MODEL_FORWARD: Any = None


def _model_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors,
    inputs_embeds: torch.Tensor | None = None,
):
    split = getattr(self, TOKEN_SPLIT_ATTR, None)
    if (
        split is None
        or self.aux_hidden_state_layers
        or not split.applies(positions.shape[0])
    ):
        return _UPSTREAM_MODEL_FORWARD(
            self, input_ids, positions, intermediate_tensors, inputs_embeds
        )
    if split.input_split:
        # The hand-off delivers this core's rows at the top of [tokens,
        # hidden] tensors, whose traced shape follows the token count.
        assert intermediate_tensors is not None
        rows = positions.shape[0] // split.ranks
        return split_model_forward(
            self,
            positions,
            intermediate_tensors["hidden_states"][:rows],
            split,
            intermediate_tensors["residual"][:rows],
        )
    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = self.embed_input_ids(input_ids)
    return split_model_forward(self, positions, inputs_embeds, split)


def check_env() -> None:
    """The expert-parallel split switches' prerequisites; raises."""
    for switch in ("ROTATED_SCATTER", "ROTATED_GATHER"):
        if (
            getattr(envs, f"TPU_PREFILL_SEQ_PARALLEL_EP_{switch}")
            and not envs.TPU_PREFILL_SEQ_PARALLEL_EP
        ):
            raise ValueError(
                f"TPU_PREFILL_SEQ_PARALLEL_EP_{switch} needs "
                "TPU_PREFILL_SEQ_PARALLEL_EP=1"
            )
    if envs.TPU_PREFILL_SEQ_PARALLEL_EP and not envs.TPU_PREFILL_SEQ_PARALLEL:
        raise ValueError("TPU_PREFILL_SEQ_PARALLEL_EP needs TPU_PREFILL_SEQ_PARALLEL=1")


def maybe_patch_deepseek_v2(*args: object, **kwargs: object) -> None:
    """Install the split-aware DeepseekV2Model.forward under
    TPU_PREFILL_SEQ_PARALLEL; it is today's forward until `arm` runs. Checks
    the split's switches first, so a bad combination fails at platform
    activation."""
    global _UPSTREAM_MODEL_FORWARD
    check_env()
    if not envs.TPU_PREFILL_SEQ_PARALLEL or _UPSTREAM_MODEL_FORWARD is not None:
        return None
    from vllm.model_executor.models import deepseek_v2

    _UPSTREAM_MODEL_FORWARD = deepseek_v2.DeepseekV2Model.forward
    deepseek_v2.DeepseekV2Model.forward = _model_forward
    logger.info("Applied TPU patch: DeepseekV2Model prefill token split forward.")
    return None


def _first_moe_layer(model) -> int | None:
    """The first MoE layer this pipeline stage holds (the model's, without
    pipeline parallelism)."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

    for index in range(model.start_layer, model.end_layer):
        if isinstance(model.layers[index].mlp, DeepseekV2MoE):
            return index
    return None


def _pipeline_refusal(model) -> str | None:
    """Why this pipeline stage of `model` cannot run split, or None. The
    split starts at the model's first MoE layer (DeepseekV2's
    ``first_k_dense_replace``), which must be on the first stage, so every
    hand-off carries split rows."""
    import torch.distributed as dist
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

    from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage

    stage, stages = get_pipeline_stage()
    tp = get_tensor_model_parallel_world_size()
    if dist.is_initialized() and tp * stages != dist.get_world_size():
        return f"a pipeline stage is not one TP group (TP {tp} x {stages} stages)"
    config = model.config
    first = getattr(config, "first_k_dense_replace", None)
    if first is None or getattr(config, "moe_layer_freq", 1) != 1:
        return "the config does not place the MoE layers after first_k_dense_replace"
    start, end = model.start_layer, model.end_layer
    if stage == 0 and first >= end:
        return (
            f"the first stage ends at layer {end}, before the first MoE layer {first}"
        )
    if stage > 0 and start <= first:
        return (
            f"stage {stage} starts at layer {start}, not after the first MoE "
            f"layer {first}"
        )
    for index in range(start, end):
        moe = isinstance(model.layers[index].mlp, DeepseekV2MoE)
        if moe != (index >= first):
            return f"layer {index} is {'' if moe else 'not '}MoE"
    return None


def _refusal(model, mesh_size: int | None = None) -> str | None:
    """Why `model` (a DeepseekV2Model) cannot run split, or None."""
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
    from vllm.model_executor.models.deepseek_v2 import (
        DeepseekV2MLAAttention,
        DeepseekV2MoE,
    )

    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    if _UPSTREAM_MODEL_FORWARD is None:
        return "the model forward is not patched"
    pipeline = get_pp_group().world_size != 1
    if pipeline and (reason := _pipeline_refusal(model)) is not None:
        return f"pipeline parallelism: {reason}"
    if get_tensor_model_parallel_world_size() < 2:
        return "no tensor parallelism"
    if getattr(model.config, "llama_4_scaling", None) is not None:
        return "llama-4 attention scaling"
    held = (model.start_layer, model.end_layer)
    if not pipeline and held != (0, len(model.layers)):
        return "the model holds a slice of the layers"
    first = _first_moe_layer(model)
    split_layers = [] if first is None else model.layers[first : model.end_layer]
    if first is None or not all(
        isinstance(layer.mlp, DeepseekV2MoE) for layer in split_layers
    ):
        return "the MoE layers are not the last layers"
    if mesh_size is not None and mesh_size != get_tensor_model_parallel_world_size():
        return f"the MoE ops' mesh has {mesh_size} cores, not the TP group's"
    for layer in split_layers:
        attn = getattr(layer.self_attn, "mla_attn", None)
        if not isinstance(layer.self_attn, DeepseekV2MLAAttention) or not isinstance(
            attn, VllmTPUMultiHeadLatentAttentionWrapper
        ):
            return f"layer {layer.layer_idx} is not TPU MLA"
        if (
            attn.q_lora_rank is None
            or attn.kimi_preprocess is not None
            or attn.g_proj is not None
            or attn.fused_qkv_a_proj is None
        ):
            return f"layer {layer.layer_idx}'s MLA projections are not q-LoRA only"
        o_proj = attn.o_proj
        if getattr(o_proj, "bias", None) is not None or not o_proj.input_is_parallel:
            return f"layer {layer.layer_idx}'s o_proj has a bias or full input"
    return None


def _rotated_places(mesh):
    """(chip coords, core on chip) per index of `mesh` when the rotated
    collectives can run over it, else None with the reason logged. Collective
    (every rank gathers every rank's device); the same answer on every rank."""
    from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index

    if small_all_reduce_op._RANK is None:
        logger.warning(
            "TPU_PREFILL_ROTATED_COLLECTIVES: the small collectives hold no rank "
            "buffer (TPU_SMALL_ALL_REDUCE off); XLA's collectives"
        )
        return None
    return small_all_reduce_op.rotated_places(
        mesh,
        ep_mesh_index(),
        "TPU_PREFILL_ROTATED_COLLECTIVES",
        "o_proj's reduce-scatter and the latents' all-gather (halving-doubling)",
        cores=tuple(rotated_collectives.SCHEDULES),
    )


def _arm_quantized_gather(backbone) -> None:
    """TPU_PREFILL_LATENT_GATHER_FP8: give each MLA wrapper the number of
    projections that read its normed q latent when its split buckets can
    gather the latent in fp8; the decision is made here, at load, outside
    Dynamo."""
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    wrappers = [
        m
        for m in backbone.modules()
        if isinstance(m, VllmTPUMultiHeadLatentAttentionWrapper)
    ]
    for wrapper in wrappers:
        wrapper.fp8_q_latent_projections = wrapper.q_latent_projections()
    logger.info(
        "TPU_PREFILL_LATENT_GATHER_FP8: %d of %d MLA layers gather the q latent "
        "in fp8, %d of them with their own indexer's projection",
        sum(w.fp8_q_latent_projections > 0 for w in wrappers),
        len(wrappers),
        sum(w.fp8_q_latent_projections == 2 for w in wrappers),
    )


def arm(model: torch.nn.Module, token_buckets: list[int]) -> bool:
    """Give the target model's DeepseekV2Model a TokenSplit when every MoE
    layer runs moe_tp_decode's stage-A prefill kernel (or, under
    TPU_PREFILL_SEQ_PARALLEL_EP, is an expert-parallel moe_tp_decode layer),
    the attention is the TPU MLA wrapper and every bucket the split serves
    divides into the MoE's chunk blocks; otherwise log why and keep today's
    path. Same decision on every rank of a stage (it reads only the model and
    the config); under pipeline parallelism the stages then agree, so a
    hand-off is split on both of its ends or on neither."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model

    from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage

    backbones = [m for m in model.modules() if isinstance(m, DeepseekV2Model)]
    split, reason, backbone = None, None, None
    if len(backbones) != 1:
        reason = "no single DeepseekV2Model"
    else:
        backbone = backbones[0]
        split, reason = _build_split(backbone, token_buckets)
    _, stages = get_pipeline_stage()
    if stages > 1:
        reason = _stages_agree(split, reason)
    if reason is not None:
        logger.warning("TPU_PREFILL_SEQ_PARALLEL: %s; off", reason)
        return False
    assert split is not None and backbone is not None
    setattr(backbone, TOKEN_SPLIT_ATTR, split)
    if split.quantized_gather:
        _arm_quantized_gather(backbone)
    logger.info(
        "TPU_PREFILL_SEQ_PARALLEL: buckets above %d tokens split the residual "
        "stream over %d cores from layer %d of %d (layers %d-%d here, input "
        "split %s, output split %s)",
        split.edge,
        split.ranks,
        split.first_layer,
        len(backbone.layers),
        backbone.start_layer,
        backbone.end_layer - 1,
        split.input_split,
        split.output_split,
    )
    return True


def _stages_agree(split: "TokenSplit | None", reason: str | None) -> str | None:
    """`reason`, or why another pipeline stage keeps today's path or splits
    differently. Collective over the pipeline group."""
    from vllm.distributed import get_pp_group

    group = get_pp_group()
    mine = None if split is None else (split.ranks, split.edge)
    seen: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(seen, mine, group=group.cpu_group)
    if reason is not None:
        return reason
    if any(other is None for other in seen):
        return f"a pipeline stage keeps today's path (per stage: {seen})"
    if len(set(seen)) != 1:
        return f"the pipeline stages split differently (ranks, edge): {seen}"
    return None


def _build_split(
    backbone, token_buckets: list[int]
) -> tuple["TokenSplit | None", str | None]:
    """This stage's TokenSplit, or why there is none."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage
    from vllm_torchtpu.layers.adapter.moe_tp_decode import arm_token_split_op

    reason = _refusal(backbone)
    runners = []
    if reason is None:
        first = _first_moe_layer(backbone)
        assert first is not None
        for index in range(first, backbone.end_layer):
            layer = backbone.layers[index]
            mlp = cast(torch.nn.Module, layer.mlp)
            found = [m for m in mlp.modules() if isinstance(m, MoERunner)]
            if len(found) != 1:
                reason = f"layer {layer.layer_idx} has no single MoE runner"
                break
            runners.append(found[0])
    slot = PrequantSlot()
    armed = []
    if reason is None:
        for runner in runners:
            op = arm_token_split_op(runner.routed_experts, slot)
            if op is None:
                reason = (
                    "a MoE layer has no moe_tp_decode stage-A prefill kernel "
                    "(or, under TPU_PREFILL_SEQ_PARALLEL_EP, no expert-parallel op)"
                )
                break
            armed.append(op)
    if reason is None and len({id(mesh) for mesh, _, _ in armed}) != 1:
        reason = "the MoE layers' ops use different meshes"
    if reason is None:
        reason = _refusal(backbone, int(armed[0][0].size))
    if reason is not None:
        return None, reason
    mesh = armed[0][0]
    ranks = int(mesh.size)
    prefill_above = max(above for _, above, _ in armed)
    edge = max(
        envs.bucket_gate_edge(envs.TPU_PREFILL_SEQ_PARALLEL_MIN_TOKENS), prefill_above
    )
    uneven = [
        n
        for n in token_buckets
        if n > edge and n % ranks == 0 and n % (token_chunks(n) * ranks)
    ]
    if uneven:
        return None, (
            f"buckets {uneven} do not split into the MoE's chunk blocks over "
            f"{ranks} cores"
        )
    first = _first_moe_layer(backbone)
    assert first is not None
    stage = runners[0].routed_experts
    rank_path = next(n for n, m in backbone.layers[first].named_modules() if m is stage)
    places = _rotated_places(mesh) if envs.TPU_PREFILL_ROTATED_COLLECTIVES else None
    pp_rank, stages = get_pipeline_stage()
    split = TokenSplit(
        mesh,
        first,
        edge,
        slot,
        rank_path,
        places,
        input_split=pp_rank > 0,
        output_split=pp_rank < stages - 1,
    )
    return split, None


def handoff_rows_fn(model: torch.nn.Module):
    """The armed split's `TokenSplit.handoff_rows` when it splits a pipeline
    hand-off, else None (hand-offs carry every token's row)."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model

    for m in model.modules():
        if isinstance(m, DeepseekV2Model):
            split = getattr(m, TOKEN_SPLIT_ATTR, None)
            if split is not None and (split.input_split or split.output_split):
                return split.handoff_rows
            return None
    return None


def uneven_split_buckets(model: torch.nn.Module, buckets) -> list[int]:
    """`TokenSplit.uneven_buckets` of the armed split; [] when none is armed."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model

    for m in model.modules():
        if isinstance(m, DeepseekV2Model):
            split = getattr(m, TOKEN_SPLIT_ATTR, None)
            return [] if split is None else split.uneven_buckets(buckets)
    return []
