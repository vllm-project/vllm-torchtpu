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
"""NemotronH's residual stream split by token across the TP ranks on large steps.

Every NemotronH layer is `norm -> mixer`, and the embedding and every mixer
end in a TP all-reduce of a bf16 [tokens, hidden] partial. On a bucket that
`dense_sequence_parallel.use_sequence_parallel` admits (>= 128 tokens per
rank), `forward` instead keeps the residual as this rank's contiguous rows:
each layer's norm reduce-scatters the previous partial, adds the residual and
normalizes its own rows, and all-gathers the normed rows for the mixer
(`_norm_body`, one op per norm). The final norm does the same. The embedding
needs no sum at all: `arm` gathers the whole table on every rank once, and
each rank looks up only its own rows before the first norm (`_embed_body`);
every other bucket's lookup reads the same table, without vLLM's TP sum of a
vocab-sharded lookup (`_embed_input_ids`).

On those buckets the all-reduces that end the mixers return their partial
unreduced (`shards_rows`, asked at trace time with the bucket's token count by
`DecodeAllReduce.all_reduce` and the MoE layer forward), so the reduce-scatter
is the only sum. Decode buckets keep the stock forward.

The collectives run on the model all-reduce's mesh (TP = EP): rank i of the
mesh owns rows [i * T / n, (i + 1) * T / n). Its rows travel between the ops
as a [T, hidden / n] array, so every shape the traced graph sees is in the
step's token count.

Armed by `DecodeAllReduce.setup` (`arm`): the deferral lives in the model's
all-reduce, so the stream is split only where that all-reduce is installed.
It pays only with both collectives on both SparseCores and the reduce-scatter
hierarchical (`SPARSE_CORE_FLAGS`), as the base's all-reduce runs: with the
libtpu defaults (one SparseCore, flat reduce-scatter) the pair costs ~50 us
more per layer than the all-reduce it replaces, more than the norms save. So
it arms only under those LIBTPU_INIT_ARGS, and splits only buckets whose
all-gather clears the SparseCore offload threshold.
"""

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_torchtpu import env_override
from vllm_torchtpu.distributed import tpu_communicator
from vllm_torchtpu.layers.adapter import (
    dense_sequence_parallel,
    dp_vocab_parallel,
    ir_ops,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class _Armed(NamedTuple):
    model_all_reduce: object  # the `DecodeAllReduce` that defers the partials
    n: int
    min_tokens: int  # fewest tokens whose all-gather the SparseCores run
    ops: dict[tuple[float, bool], Any]  # (eps, adds a residual) -> norm op
    embed_op: Any  # (ids, table, weight) -> the first layer's norm of its rows


# LIBTPU_INIT_ARGS the split stream needs (module docstring).
SPARSE_CORE_FLAGS = {
    "--xla_tpu_use_single_sparse_core_for_reduce_scatter_offload": "false",
    "--xla_tpu_use_single_sparse_core_for_all_gather_offload": "false",
    "--xla_tpu_enable_sparse_core_hierarchical_reduce_scatter": "true",
}
ALL_GATHER_OFFLOAD_FLAG = "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes"

_ARMED: _Armed | None = None
_ORIGINAL_FORWARD = None
_ORIGINAL_EMBED = None
# Buffer of the embedding module holding the whole [vocab, hidden] table.
TABLE_ATTR = "_nemotron_h_full_table"
# Ops per (mesh, eps, residual) for the process, so a second load reuses them.
_OPS: dict[tuple, Any] = {}


def _norm_body(x, *rest, axis: str, eps: float):
    """`RMSNorm(x)` or `RMSNorm(x, residual)` of the TP sum of the partials
    `x` [T, H], on this rank's rows, inside shard_map: the normed rows of
    every rank [T, H] and this rank's new residual rows as [T, H / n]. The
    arithmetic is the `tpu` providers' (`ir_ops`): the residual add rounded to
    the activation dtype, then the norm in float32."""
    *residual, weight = rest
    rows = lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)
    if residual:
        added = rows.astype(jnp.float32) + residual[0].reshape(rows.shape)
        rows = added.astype(x.dtype)
    r32 = rows.astype(jnp.float32)
    variance = jnp.mean(r32 * r32, axis=-1, keepdims=True)
    normed = r32 * lax.rsqrt(variance + eps) * weight.astype(jnp.float32)
    gathered = lax.all_gather(normed.astype(x.dtype), axis, axis=0, tiled=True)
    return gathered, rows.reshape(x.shape[0], -1)


def _mesh_index(axis: str, n: int):
    """This device's index on mesh `axis`. torch_tpu's SPMD compile refuses
    the partition id `lax.axis_index` lowers to; a reduce-scatter of 0..n-1
    leaves n * index on each device, exactly (int32)."""
    total = lax.psum_scatter(
        jnp.arange(n, dtype=jnp.int32), axis, scatter_dimension=0, tiled=True
    )
    return total[0] // n


def _embed_body(ids, table, weight, *, axis: str, eps: float, n: int):
    """The embedding and the first layer's `RMSNorm` on this rank's rows,
    inside shard_map: each rank looks up its own token rows in the whole
    table, so no collective sums a vocab-sharded lookup. Returns what
    `_norm_body` returns for those rows (no residual: it is the embedding)."""
    tokens = ids.shape[0]
    start = _mesh_index(axis, n) * (tokens // n)
    mine = lax.dynamic_slice_in_dim(ids, start, tokens // n)
    rows = jnp.take(table, mine, axis=0, mode="clip")
    r32 = rows.astype(jnp.float32)
    variance = jnp.mean(r32 * r32, axis=-1, keepdims=True)
    normed = r32 * lax.rsqrt(variance + eps) * weight.astype(jnp.float32)
    gathered = lax.all_gather(normed.astype(rows.dtype), axis, axis=0, tiled=True)
    return gathered, rows.reshape(tokens, -1)


def _get_embed_op(mesh, n: int, eps: float):
    key = ("embed", mesh, n, eps)
    op = _OPS.get(key)
    if op is None:
        op = _OPS[key] = _build_embed_op(mesh, n, eps)
    return op


def _build_embed_op(mesh, n: int, eps: float):
    """torch op (ids [T], table [V, H], weight [H]) ->
    (normed [T, H], residual [T, H / n])."""
    axis = mesh.axis_names[0]
    spec = P(axis)
    in_specs = (P(), P(), P())
    sharded = jax.shard_map(
        functools.partial(_embed_body, axis=axis, eps=eps, n=n),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=(spec, spec),
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        ids: jax.Array, table: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        args = (ids, table, weight)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, in_specs))
        )

    op = pallas.jax_op(
        f"pallas::nemotron_h_split_residual_embed_{len(_OPS)}",
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(spec, spec),
    )
    op.register_fake(
        lambda ids, table, weight: (
            table.new_empty((ids.shape[0], table.shape[1])),
            table.new_empty((ids.shape[0], table.shape[1] // n)),
        )
    )
    return op


def replicate_embedding_table(embedding, group) -> None:
    """Register the whole [vocab, hidden] table of the vocab-parallel
    `embedding` on every rank of `group` (its TP group) as its `TABLE_ATTR`
    buffer, gathered from the ranks' shards at load: a lookup then needs no
    TP sum. The table is the checkpoint's (no added or padded rows); a later
    in-place update of the shards does not reach it."""
    shard = embedding.weight.detach()
    start = int(embedding.shard_indices.org_vocab_start_index)
    end = int(embedding.shard_indices.org_vocab_end_index)
    if shard.shape[0] != end - start or embedding.num_added_embeddings:
        raise ValueError(
            f"embedding shard {tuple(shard.shape)} holds padded or added rows "
            f"(vocab rows {start}..{end})"
        )
    bounds = [None] * group.world_size
    torch.distributed.all_gather_object(bounds, (start, end), group=group.cpu_group)
    # Bytes over the CPU group: gloo's collectives take uint8.
    mine = shard.cpu().contiguous().view(torch.uint8)
    shards = [torch.empty_like(mine) for _ in range(group.world_size)]
    torch.distributed.all_gather(shards, mine, group=group.cpu_group)
    ordered = sorted(zip(bounds, shards), key=lambda pair: pair[0])
    edges = [edge for (lo, hi), _ in ordered for edge in (lo, hi)]
    if (
        edges[0] != 0
        or edges[-1] != embedding.org_vocab_size
        or edges[1:-1:2] != edges[2::2]
    ):
        raise ValueError(f"embedding shards {bounds} do not tile the vocab")
    table = torch.cat([t for _, t in ordered]).view(shard.dtype).to(shard.device)
    embedding.register_buffer(TABLE_ATTR, table, persistent=False)


def _get_op(mesh, n: int, eps: float, with_residual: bool):
    key = (mesh, n, eps, with_residual)
    op = _OPS.get(key)
    if op is None:
        op = _OPS[key] = _build_op(mesh, n, eps, with_residual)
    return op


def _build_op(mesh, n: int, eps: float, with_residual: bool):
    """torch op (partial [T, H], [residual [T, H / n],] weight [H]) ->
    (normed [T, H], residual [T, H / n])."""
    axis = mesh.axis_names[0]
    spec = P(axis)
    in_specs = (spec, spec, P()) if with_residual else (spec, P())
    sharded = jax.shard_map(
        functools.partial(_norm_body, axis=axis, eps=eps),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=(spec, spec),
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    if with_residual:

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            args = (x, residual, weight)
            return sharded(
                *(
                    jax.device_put(a, NamedSharding(mesh, s))
                    for a, s in zip(args, in_specs)
                )
            )

    else:

        def fn(x: jax.Array, weight: jax.Array) -> tuple[jax.Array, jax.Array]:
            args = (x, weight)
            return sharded(
                *(
                    jax.device_put(a, NamedSharding(mesh, s))
                    for a, s in zip(args, in_specs)
                )
            )

    op = pallas.jax_op(
        f"pallas::nemotron_h_split_residual_norm_{len(_OPS)}",
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(spec, spec),
    )
    # vLLM traces with a dynamic token dimension.
    op.register_fake(
        lambda x, *args: (
            torch.empty_like(x),
            x.new_empty((x.shape[0], x.shape[1] // n)),
        )
    )
    return op


def _norms(model) -> list[RMSNorm]:
    layers = model.layers[model.start_layer : model.end_layer]
    return [layer.norm for layer in layers] + [model.norm_f]


def _refusal(vllm_config, moe_layers_partial: bool) -> str | None:
    """Why the split stream cannot serve this deployment, or None."""
    if not moe_layers_partial:
        return "an MoE layer's forward cannot leave its TP sum unreduced"
    if not ir_ops.tpu_rms_norm_selected():
        # `_norm_body` computes the `tpu` providers' arithmetic.
        return "RMSNorm does not dispatch to the tpu IR providers"
    if vllm_config.model_config.dtype != torch.bfloat16:
        # The model all-reduce defers only bf16 partials (`all_reduce`).
        return f"activations in {vllm_config.model_config.dtype}, not bfloat16"
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        return "pipeline parallelism"
    if vllm_config.model_config.enable_prompt_embeds:
        return "prompt embeddings"
    if vllm_config.speculative_config is not None:
        return "speculative decoding (auxiliary hidden states)"
    if getattr(vllm_config, "weight_transfer_config", None) is not None:
        return "in-place weight updates (the gathered embedding table would go stale)"
    return None


def _table_refusal(embedding) -> str | None:
    """Why `replicate_embedding_table` cannot gather `embedding`, or None.
    Reads only what every rank holds alike, so all ranks decline together."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
        return "the embedding is quantized"
    if embedding.num_embeddings_padded != embedding.org_vocab_size:
        return "the embedding's vocab is padded or extended"
    if getattr(embedding, dp_vocab_parallel.DP_VOCAB_ATTR, False):
        return "the embedding shards over DP x TP"
    return None


def arm(
    model_all_reduce, model, vllm_config, mesh, n: int, moe_layers_partial: bool
) -> None:
    """Split `model`'s residual stream on large buckets, over `mesh` (the
    model all-reduce's, `n` devices), when LIBTPU_INIT_ARGS put its
    collectives on both SparseCores and every MoE layer can leave its TP sum
    to the next norm (`moe_layers_partial`). Called on every rank by
    `DecodeAllReduce.setup`, at load, before any trace."""
    global _ARMED
    reason = _refusal(vllm_config, moe_layers_partial)
    if reason is not None:
        logger.info("NemotronH sequence-parallel residual stays off: %s.", reason)
        return
    flags = env_override.libtpu_init_flags()
    missing = [
        f"{name}={value}"
        for name, value in SPARSE_CORE_FLAGS.items()
        if flags.get(name, "").lower() != value
    ]
    if ALL_GATHER_OFFLOAD_FLAG not in flags:
        missing.append(f"{ALL_GATHER_OFFLOAD_FLAG}=<bytes>")
    if missing:
        logger.info(
            "NemotronH sequence-parallel residual stays off: LIBTPU_INIT_ARGS "
            "lacks %s.",
            " ".join(missing),
        )
        return
    backbone = model.model
    hidden = backbone.config.hidden_size
    # The all-gather output is bf16 [tokens, hidden].
    min_tokens = -(-int(flags[ALL_GATHER_OFFLOAD_FLAG]) // (2 * hidden))
    for norm in _norms(backbone):
        if not (
            isinstance(norm, RMSNorm)
            and norm.has_weight
            and norm.variance_size_override is None
        ):
            raise ValueError(f"not a plain weighted RMSNorm: {norm}")
    if hidden % n:
        raise ValueError(f"hidden {hidden} does not split over {n} ranks")
    ops = {}
    for norm in _norms(backbone):
        for with_residual in (False, True):
            key = (norm.variance_epsilon, with_residual)
            ops[key] = _get_op(mesh, n, *key)
    first_norm = backbone.layers[backbone.start_layer].norm
    embed_op = _get_embed_op(mesh, n, first_norm.variance_epsilon)
    if getattr(backbone.embed_tokens, TABLE_ATTR, None) is None:
        from vllm.distributed.parallel_state import get_tp_group

        reason = _table_refusal(backbone.embed_tokens)
        if reason is not None:
            logger.info("NemotronH sequence-parallel residual stays off: %s.", reason)
            return
        replicate_embedding_table(backbone.embed_tokens, get_tp_group())
    _ARMED = _Armed(model_all_reduce, n, min_tokens, ops, embed_op)
    logger.info(
        "NemotronH sequence-parallel residual: buckets of >= %d tokens (and >= "
        "%d per rank) reduce-scatter each layer's partial, normalize its own "
        "rows and all-gather them.",
        min_tokens,
        dense_sequence_parallel.MIN_TOKENS_PER_RANK,
    )


def disarm() -> None:
    global _ARMED
    _ARMED = None


def shards_rows(num_tokens) -> bool:
    """Whether a step of `num_tokens` tokens runs the split residual stream,
    and so defers its TP all-reduces of [num_tokens, hidden] partials.
    Branches on the token count (a shape guard: `shape_variants`)."""
    if _ARMED is None:
        return False
    return (
        dense_sequence_parallel.use_sequence_parallel(num_tokens, _ARMED.n)
        and num_tokens >= _ARMED.min_tokens
    )


def _check_installed() -> None:
    installed = tpu_communicator.installed_model_all_reduce()
    if _ARMED is None or installed is not _ARMED.model_all_reduce:
        raise RuntimeError(
            "NemotronH sequence-parallel residual is armed, but the model's "
            "all-reduce that defers the partials it sums is not installed."
        )


def norm(
    module: RMSNorm, partial: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """`module(sum of partials[, residual])` on this rank's rows: the normed
    rows of every rank [T, H] and this rank's new residual [T, H / n]."""
    assert _ARMED is not None
    op = _ARMED.ops[(module.variance_epsilon, residual is not None)]
    if residual is None:
        return op(partial, module.weight)
    return op(partial, residual, module.weight)


def forward(
    model, input_ids: torch.Tensor, inputs_embeds: torch.Tensor | None = None
) -> torch.Tensor:
    """`NemotronHModel.forward` (vLLM v0.34.0) with the residual stream split
    by token: the same embedding, layers and norms on one PP rank, without
    auxiliary hidden states."""
    _check_installed()
    pp = get_pp_group()
    if not (pp.is_first_rank and pp.is_last_rank):
        raise NotImplementedError(
            "NemotronH sequence-parallel residual runs without PP."
        )
    if inputs_embeds is not None:
        raise NotImplementedError(
            "NemotronH sequence-parallel residual takes input ids, not embeddings."
        )
    if model.aux_hidden_state_layers:
        raise NotImplementedError(
            "NemotronH sequence-parallel residual keeps no auxiliary hidden states."
        )
    layers = model.layers[model.start_layer : model.end_layer]
    table = getattr(model.embed_tokens, TABLE_ATTR)
    normed, residual = _ARMED.embed_op(input_ids, table, layers[0].norm.weight)
    partial = layers[0].mixer(normed)
    for layer in layers[1:]:
        normed, residual = norm(layer.norm, partial, residual)
        partial = layer.mixer(normed)
    normed, _ = norm(model.norm_f, partial, residual)
    return normed


def _model_forward(
    self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
):
    """`NemotronHModel.forward` as `patch_model_forward` installs it: a module
    function, since the lean AOT forward (`compilation/lean_forward`) only
    rewrites a transformed forward without a closure."""
    tokens = input_ids if input_ids is not None else inputs_embeds
    if not shards_rows(tokens.shape[0]):
        return _ORIGINAL_FORWARD(
            self, input_ids, positions, intermediate_tensors, inputs_embeds
        )
    return forward(self, input_ids, inputs_embeds)


def _embed_input_ids(self, input_ids):
    """`NemotronHModel.embed_input_ids` as `patch_model_forward` installs it:
    a lookup in the whole table once `arm` has gathered it (no TP sum), else
    vLLM's vocab-parallel embedding."""
    table = getattr(self.embed_tokens, TABLE_ATTR, None)
    if table is None:
        return _ORIGINAL_EMBED(self, input_ids)
    return torch.nn.functional.embedding(input_ids, table)


def patch_model_forward() -> None:
    """Route `NemotronHModel.forward` to `forward` on the buckets
    `shards_rows` admits, and its embedding to the whole table once gathered.
    vLLM compiles that method as one unit and the residual stream spans all
    of it, so no layer-level hook reaches it."""
    global _ORIGINAL_FORWARD, _ORIGINAL_EMBED
    from vllm.model_executor.models.nemotron_h import NemotronHModel

    if _ORIGINAL_FORWARD is not None:
        return
    _ORIGINAL_FORWARD = NemotronHModel.forward
    _ORIGINAL_EMBED = NemotronHModel.embed_input_ids
    functools.update_wrapper(_model_forward, _ORIGINAL_FORWARD)
    functools.update_wrapper(_embed_input_ids, _ORIGINAL_EMBED)
    NemotronHModel.forward = _model_forward
    NemotronHModel.embed_input_ids = _embed_input_ids
