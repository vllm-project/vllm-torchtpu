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
"""Exact full-vocabulary sampling for the rows the single pass cannot certify."""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.flash_nucleus.common import (
    INT32_MAX,
    SAMPLING_EPS,
    FlashNucleusConfig,
    SamplingParams,
    gumbel_noise,
    project_logits,
    threefry_uniform,
)
from vllm_torchtpu.kernels.flash_nucleus.sampler import CertifiedSample

# Rows per chunk: bounds the materialized logits to [8, global vocab] float32.
FALLBACK_CHUNK_ROWS = 8
_INT32_MIN = int(jnp.iinfo(jnp.int32).min)


class _Rows(NamedTuple):
    """Per-row inputs of the fallback; every leaf has leading dim ``rows``."""

    x: jax.Array
    inv_temp: jax.Array
    row_ids: jax.Array
    params: SamplingParams
    fast: CertifiedSample


def _quaternary_search(
    num_bits: int, holds: Callable[[jax.Array], jax.Array], *, signed: bool
) -> jax.Array:
    """Largest int32 key per row for which ``holds`` is true.

    ``holds`` maps int32 probes (a scalar in the first round, ``[rows]``
    afterwards) to ``[rows]`` bools and must be true up to some cutoff and
    false above it. A signed search covers every ``num_bits``-bit key, an
    unsigned one ``[0, 2**num_bits)``. Each round resolves two bits.
    """

    def num_holding(probes: list[jax.Array]) -> jax.Array:
        held = [holds(probe).astype(jnp.int32) for probe in probes]
        return functools.reduce(operator.add, held)

    # A signed search starts two quarters below zero.
    first_quarter = -2 if signed else 0
    top_shift = num_bits - 2
    prefix = (
        num_holding([jnp.int32((first_quarter + i) << top_shift) for i in (1, 2, 3)])
        + first_quarter
    ) << top_shift

    def refine(round_index: jax.Array, prefix: jax.Array) -> jax.Array:
        shift = top_shift - 2 * round_index
        probes = [prefix | (jnp.int32(i) << shift) for i in (1, 2, 3)]
        return prefix | (num_holding(probes) << shift)

    return lax.fori_loop(1, num_bits // 2, refine, prefix)


def _ordered_keys(x: jax.Array) -> jax.Array:
    """int32 keys ordered like float32 ``x``; ``-0.0`` and ``+0.0`` share one."""
    bits = lax.bitcast_convert_type(jnp.where(x == 0.0, 0.0, x), jnp.int32)
    return jnp.where(bits < 0, bits ^ INT32_MAX, bits)


def _sample_chunk(
    rows: _Rows,
    weight: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    vocab_size: jax.Array,
    config: FlashNucleusConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact ``(tokens, log_probs, ranks)`` for one chunk of rows.

    Rows the single pass certified keep their token and log-prob and only get
    their rank computed; resampling them would bias the draw.
    """
    logits = project_logits(rows.x, weight, config)
    columns = jnp.arange(logits.shape[1], dtype=jnp.int32)
    num_tokens = logits.shape[1] - num_padding.astype(jnp.int32).reshape(())
    logits = jnp.where(columns < num_tokens, logits, -jnp.inf)
    token_ids = columns + vocab_start.astype(jnp.int32).reshape(())
    is_token = logits > -jnp.inf

    params = rows.params
    is_greedy = params.temperatures <= SAMPLING_EPS
    has_top_k = (params.top_k > 0) & (params.top_k < vocab_size)
    has_top_p = params.top_p < 1.0

    max_logit = jnp.max(logits, axis=-1, keepdims=True)
    shifted = (logits - max_logit) * rows.inv_temp[:, None]
    exp_all = jnp.exp(shifted)
    log_total = jnp.log(jnp.sum(exp_all, axis=-1))

    keys = jnp.where(is_token, _ordered_keys(logits), _INT32_MIN)

    def at_least_k_above(probe: jax.Array) -> jax.Array:
        return jnp.sum(keys >= jnp.reshape(probe, (-1, 1)), axis=-1) >= params.top_k

    kth_key = _quaternary_search(32, at_least_k_above, signed=True)
    keep = is_token & (~has_top_k[:, None] | (keys >= kth_key[:, None]))

    kept_exp = jnp.where(keep, exp_all, jnp.float32(0.0))
    probs = kept_exp / jnp.sum(kept_exp, axis=-1, keepdims=True)

    def mass_reaches_p(probe: jax.Array) -> jax.Array:
        threshold = lax.bitcast_convert_type(jnp.reshape(probe, (-1, 1)), jnp.float32)
        mass = jnp.sum(jnp.where(probs >= threshold, probs, 0.0), axis=-1)
        return mass >= params.top_p

    # The bit pattern of a probability (at most 1.0 = 0x3F800000) is below 2**30.
    threshold = lax.bitcast_convert_type(
        _quaternary_search(30, mass_reaches_p, signed=False), jnp.float32
    )
    keep = keep & (~has_top_p[:, None] | (probs >= threshold[:, None]))

    uniform = threefry_uniform(
        params.seed0[:, None],
        params.seed1[:, None],
        token_ids[None, :],
        rows.row_ids[:, None],
    )
    sampled = jnp.argmax(
        jnp.where(keep, shifted, -jnp.inf) + gumbel_noise(uniform), axis=-1
    )
    choice = jnp.where(is_greedy, jnp.argmax(logits, axis=-1), sampled)
    chosen_logit = jnp.take_along_axis(logits, choice[:, None], axis=-1)[:, 0]

    fast = rows.fast
    fast_logit = jnp.max(
        jnp.where(token_ids[None, :] == fast.tokens[:, None], logits, -jnp.inf),
        axis=-1,
    )
    token_logit = jnp.where(fast.certified, fast_logit, chosen_logit)
    tokens = jnp.where(fast.certified, fast.tokens, token_ids[choice])
    log_probs = jnp.where(
        fast.certified,
        fast.log_probs,
        (chosen_logit - max_logit[:, 0]) * rows.inv_temp - log_total,
    )
    ranks = jnp.sum(is_token & (logits >= token_logit[:, None]), axis=-1)
    return tokens.astype(jnp.int32), log_probs, ranks.astype(jnp.int32)


def exact_fallback(
    x: jax.Array,
    weight: jax.Array,
    params: SamplingParams,
    inv_temp: jax.Array,
    fast: CertifiedSample,
    needs_fallback: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    vocab_size: jax.Array,
    *,
    config: FlashNucleusConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Recomputes the rows flagged in ``needs_fallback`` from full logits.

    The flagged rows are moved to the front and processed
    ``FALLBACK_CHUNK_ROWS`` at a time, so the cost grows with the number of
    flagged rows rather than with where they sit in the batch.

    Returns:
      ``(tokens, log_probs, ranks)``, each ``[batch]``.
    """
    batch = x.shape[0]
    chunk_rows = min(batch, FALLBACK_CHUNK_ROWS)
    num_chunks = -(-batch // chunk_rows)
    order = jnp.argsort(~needs_fallback, stable=True)

    def to_chunks(leaf: jax.Array) -> jax.Array:
        leaf = leaf[order]
        padding = ((0, num_chunks * chunk_rows - batch),) + ((0, 0),) * (leaf.ndim - 1)
        return jnp.pad(leaf, padding).reshape(num_chunks, chunk_rows, *leaf.shape[1:])

    rows = _Rows(
        x=x,
        inv_temp=inv_temp,
        row_ids=jnp.arange(batch, dtype=jnp.uint32),
        params=params,
        fast=fast,
    )
    chunks = jax.tree.map(to_chunks, rows)
    num_flagged = jnp.sum(needs_fallback)

    def run_chunk(_, indexed_chunk):
        index, chunk = indexed_chunk
        result = lax.cond(
            index * chunk_rows < num_flagged,
            lambda: _sample_chunk(
                chunk, weight, vocab_start, num_padding, vocab_size, config
            ),
            lambda: (chunk.fast.tokens, chunk.fast.log_probs, chunk.fast.ranks),
        )
        return None, result

    _, results = lax.scan(run_chunk, None, (jnp.arange(num_chunks), chunks))
    restore = jnp.argsort(order)
    tokens, log_probs, ranks = (
        leaf.reshape(num_chunks * chunk_rows)[:batch][restore] for leaf in results
    )
    return tokens, log_probs, ranks
