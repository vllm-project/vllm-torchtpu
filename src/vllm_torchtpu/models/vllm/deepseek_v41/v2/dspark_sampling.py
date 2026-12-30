# SPDX-License-Identifier: Apache-2.0
"""Fixed-envelope slot-major DSpark sampling and final mHC collapse."""

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.logits_head import logits_head
from vllm_torchtpu.kernels.markov_sampling import gumbel_samples, sample_slot
from vllm_torchtpu.kernels.uniform_draws import random_words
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


def gumbel_drafts(
    logits: jax.Array,
    embedding: jax.Array,
    markov_weight: jax.Array,
    anchors: jax.Array,
    temperatures: jax.Array,
    q_temperatures: jax.Array,
    state: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``gumbel_samples`` with the noise ``uniform_draws`` gives for ``state``:
    drafts [5m], q rows [5m, vocab], log q of the drafts [5m], next state."""
    words, state = random_words(state, *logits.shape)
    drafts, q, logq = gumbel_samples(
        logits, words, embedding, markov_weight, anchors, temperatures, q_temperatures
    )
    return drafts, q, logq, state


@functools.cache
def initialize_gumbel_drafts():
    op = pallas.jax_op(
        "pallas::dspark_gumbel_drafts",
        gumbel_drafts,
        mesh=None,
        input_partition_specs=cast(Any, (P(),) * 7),
    )
    op.register_fake(
        lambda logits, e, mw, anchors, temps, q_temps, state: (
            anchors.new_empty((logits.shape[0],), dtype=torch.int32),
            torch.empty_like(logits),
            q_temps.new_empty((logits.shape[0],)),
            torch.empty_like(state),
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
