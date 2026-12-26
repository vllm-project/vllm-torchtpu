# SPDX-License-Identifier: Apache-2.0
"""Fixed-envelope slot-major DSpark sampling and final mHC collapse."""

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.logits_head import logits_head, logits_head_pair
from vllm_torchtpu.kernels.markov_sampling import sample_slot
from vllm_torchtpu.models.vllm.deepseek_v41.common.mhc import _collapse_flat
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import get_pallas_op_mesh


def samples(
    logits: jax.Array,
    embedding: jax.Array,
    markov_weight: jax.Array,
    anchors: jax.Array,
) -> jax.Array:
    previous = anchors
    tokens = []
    for slot in range(logits.shape[0] // anchors.shape[0]):
        previous = sample_slot(embedding[previous], markov_weight, logits, slot=slot)
        tokens.append(previous)
    return jnp.stack(tokens, axis=1).astype(jnp.int64)


def initialize_samples():
    op = pallas.jax_op(
        "pallas::dspark_slot_major_samples",
        samples,
        mesh=None,
        input_partition_specs=cast(Any, (P(),) * 4),
    )
    op.register_fake(
        lambda logits, e, mw, anchors: anchors.new_empty(
            (anchors.shape[0], logits.shape[0] // anchors.shape[0])
        )
    )
    return op


@functools.cache
def initialize_logits_head():
    # Cached: the target model's compute_logits and the drafter share one op.
    op = pallas.jax_op(
        "pallas::logits_head",
        logits_head,
        mesh=None,
        input_partition_specs=cast(Any, (P(),) * 2),
    )
    op.register_fake(
        lambda hidden, weight: hidden.new_empty((hidden.shape[0], weight.shape[0]))
    )
    return op


# Single character: torch_tpu's local-shape helper iterates a spec entry.
_PAIR_AXIS = "p"


@functools.cache
def initialize_logits_head_pair():
    """``logits_head`` with each chip's two cores splitting the weight's tiles
    (``logits_head_pair``), over the EP mesh. The op takes (hidden, weight,
    rank) with rank [1, 1] this core's mesh index, and every rank must call it
    with the same shapes."""
    from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, mesh_chip_groups

    mesh = build_ep_mesh(axis_name=_PAIR_AXIS)
    if mesh is None:
        raise RuntimeError("the chip-pair logits head needs an expert-parallel mesh")
    chip_pairs = mesh_chip_groups(mesh)
    if any(len(g) != 2 for g in chip_pairs):
        raise ValueError(f"the chip-pair head needs two cores a chip: {chip_pairs}")
    mates = {r: (g[1 - h], h) for g in chip_pairs for h, r in enumerate(g)}
    ids = tuple(mates[r] for r in range(len(mates)))

    def local(hidden, weight, rank):
        return logits_head_pair(hidden, weight, jnp.asarray(ids, jnp.int32)[rank[0, 0]])

    def head(hidden: jax.Array, weight: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_PAIR_AXIS, None),) * 3,
            out_specs=P(_PAIR_AXIS, None),
            check_vma=False,
        )(hidden, weight, rank)

    op = pallas.jax_op(
        "pallas::logits_head_pair",
        head,
        mesh=mesh,
        input_partition_specs=cast(Any, (P(_PAIR_AXIS, None),) * 3),
        output_partition_specs=P(_PAIR_AXIS, None),
    )
    op.register_fake(
        lambda hidden, weight, rank: hidden.new_empty(
            (hidden.shape[0], weight.shape[0])
        )
    )
    return op


def collapse_flat(flat: jax.Array, coeff: jax.Array) -> jax.Array:
    return _collapse_flat(flat, coeff).astype(flat.dtype)


def initialize_collapse():
    op = pallas.jax_op(
        "pallas::dspark_flat_collapse",
        collapse_flat,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(Any, (P(), P())),
    )
    op.register_fake(
        lambda flat, coeff: flat.new_empty(
            (flat.shape[0], flat.shape[1] // coeff.shape[1])
        )
    )
    return op
