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
"""Experimental decode preparation boundaries for measured decode buckets.

These functions keep communication and SparseCore producers outside the
TensorCore preparation call. Callers retain their general-shape paths and
pass their static fusion mode to `admit`.
"""

import enum

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class FusionMode(enum.Enum):
    AUTO = "auto"  # fuse where admitted, otherwise fall back and log once
    OFF = "off"  # always take the native path (A/B baseline)
    REQUIRE = "require"  # raise when a decode-sized call cannot fuse


# Measured buckets per region. A count above a region's largest bucket is a
# prefill-sized call and falls back silently, even under REQUIRE.
INDEXER_TOKENS = frozenset({128, 256, 288, 384, 512})
SWA_PACK_TOKENS = frozenset({96, 192, 288})
# (tokens, requests): the region builds token x request matrices.
MAIN_RECORD_BATCHES = frozenset({(96, 16), (192, 32), (288, 32), (288, 48)})
# The main-record kernel's one-hot gather costs O(T * requests * columns);
# smaller page tables than the largest measured one are strictly cheaper.
MAIN_RECORD_MAX_COLUMNS = 772
MEASURED_TPU_VERSION = 7


def _parse_mode(mode: str | FusionMode) -> FusionMode:
    return FusionMode(mode.lower()) if isinstance(mode, str) else mode


def admit(
    region: str,
    problem: str | None = None,
    *,
    tokens: int | tuple[int, ...] | None = None,
    buckets: frozenset | None = None,
    backend: bool = True,
    report: bool = True,
    mode: str | FusionMode = FusionMode.AUTO,
) -> bool:
    """Return whether ``region`` takes its fused path under static ``mode``."""
    policy = _parse_mode(mode)
    if policy is FusionMode.OFF:
        return False
    if backend and jax.default_backend() != "tpu":
        return False  # interpret/CPU runs always take the native path
    if buckets is not None and tokens not in buckets:
        count = tokens[0] if isinstance(tokens, tuple) else tokens
        largest = max(b[0] if isinstance(b, tuple) else b for b in buckets)
        if count is not None and count > largest:
            return False
        if problem is None:
            problem = f"{tokens} is not a measured bucket {sorted(buckets)}"
    if problem is None:
        return True
    if not report:
        return False
    if policy is FusionMode.REQUIRE:
        raise NotImplementedError(
            f"DSv4.1 decode fusion '{region}' is required but unavailable: "
            f"{problem}. Add a measured bucket or pass mode='auto' to allow "
            "the native path."
        )
    logger.warning_once("DSv4.1 decode fusion '%s' falls back: %s", region, problem)
    return False


def first_problem(*checks: tuple[bool, str]) -> str | None:
    """Description of the first failed ``(ok, description)`` layout check."""
    return next((description for ok, description in checks if not ok), None)


def tpu_version_problem(version: int = MEASURED_TPU_VERSION) -> str | None:
    """Buckets were measured on one TPU generation; others keep native paths."""
    if jax.default_backend() != "tpu":
        return None  # `admit` reports the backend itself, silently
    actual = get_tpu_version()
    return None if actual == version else f"TPU v{actual} (measured on v{version})"


def token_request_ids(starts: jax.Array, tokens: int) -> jax.Array:
    """Map each token row to its request index, clamping tail padding to the last."""
    requests = starts.shape[0] - 1
    ends = starts[1:] - starts[0]
    rows = jnp.arange(tokens, dtype=ends.dtype)
    count = jnp.sum(rows[:, None] >= ends[None, :], axis=1, dtype=jnp.int32)
    return jnp.minimum(count, requests - 1)


def take_along(values, indices, axis):
    """Explicit batched gather; retain singleton dimensions for Mosaic."""
    batch = tuple(i for i in range(values.ndim) if i != axis)
    return lax.gather(
        values,
        indices[..., None],
        lax.GatherDimensionNumbers(
            offset_dims=(),
            collapsed_slice_dims=(axis,),
            start_index_map=(axis,),
            operand_batching_dims=batch,
            start_indices_batching_dims=batch,
        ),
        slice_sizes=(1,) * values.ndim,
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def fuse_function(fn, args, *, name, interpret=False):
    """Real Pallas boundary, with the same externally visible array outputs."""
    out_shape = jax.eval_shape(fn, *args)
    leaves, tree = jax.tree.flatten(out_shape)

    def kernel(*refs):
        outputs = fn(*(r[...] for r in refs[: len(args)]))
        for ref, value in zip(refs[len(args) :], jax.tree.leaves(outputs)):
            ref[...] = value

    call = pl.pallas_call(
        kernel,
        out_shape=tuple(leaves),
        name=name,
        interpret=interpret,
        compiler_params=None if interpret else _half_vmem(),
    )
    return lambda *xs: jax.tree.unflatten(tree, call(*xs))


def _half_vmem() -> pltpu.CompilerParams:
    return pltpu.CompilerParams(
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes // 2
    )


def pack_matrix(records, values, *, base, capacity, padded):
    """Pack SWA updates for 64-record pages, reserving page zero as null."""
    n = values.shape[0]
    local = jnp.where(
        (max(base, 64) <= records.T) & (base + capacity > records.T),
        records.T - base,
        capacity,
    )
    idx = jnp.arange(n, dtype=jnp.int32)[:, None]
    ranks = jnp.sum(
        (local > local.T) | ((local == local.T) & (idx > idx.T)), axis=1, keepdims=True
    )
    permutation = idx == ranks.T
    ids = jnp.sum(jnp.where(permutation, local.T, 0), axis=1, keepdims=True)
    next_ids = jnp.concatenate((ids[1:], jnp.full((1, 1), capacity, jnp.int32)), axis=0)
    pairs = ids // 2
    boundary = (ids < capacity) & (
        jnp.concatenate(
            (jnp.ones((1, 1), jnp.int32), (pairs[1:] != pairs[:-1]).astype(jnp.int32)),
            axis=0,
        )
        != 0
    )
    even = ids % 2 == 0
    odd = (~even) | (next_ids // 2 == pairs)
    # Upcast to float32 with Precision.HIGHEST so the MXU matmul preserves all
    # 16 payload bits of each uint16 BF16 bit-pattern without default BF16
    # operand truncation (float32 has 24 bits of exact integer mantissa).
    value_bits = lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.uint32)
    bits = jnp.dot(
        permutation.astype(jnp.float32),
        value_bits.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ).astype(jnp.uint32)
    next_bits = jnp.concatenate((bits[1:], jnp.zeros((1, 512), jnp.uint32)), axis=0)
    low = jnp.where(even, bits, jnp.uint32(0))
    high = jnp.where(odd, jnp.where(even, next_bits, bits), jnp.uint32(0))
    words = lax.bitcast_convert_type(low | (high << 16), jnp.int32)
    masks = jnp.where(even, jnp.int32(65535), jnp.int32(0)) | jnp.where(
        odd, jnp.int32(-65536), jnp.int32(0)
    )
    # Row-major [1, padded]: a [padded, 1] column spends a whole lane tile per
    # id, and flattening it outside the region is a relayout.
    pairs = jnp.pad(
        jnp.where(boundary, pairs, -1), ((0, padded - n), (0, 0)), constant_values=-1
    ).T
    masks = jnp.broadcast_to(jnp.pad(masks, ((0, padded - n), (0, 0))), (padded, 128))
    words = jnp.pad(words, ((0, padded - n), (0, 0)))
    # Emit segment-major 128-word rows (row j * padded + p is segment j of
    # pair p) so rows stay lane-aligned for SparseCore without a relayout copy;
    # row r reads mask row r % padded.
    return (
        jnp.concatenate(
            [jnp.where(pairs >= 0, pairs * 4 + j, -1) for j in range(4)], axis=1
        ),
        masks,
        jnp.concatenate([words[:, 128 * j : 128 * (j + 1)] for j in range(4)], axis=0),
    )


def swa_word_pool_pack(records, values, *, capacity, padded, interpret=False):
    """Sort and pair SWA records into segment-major 128-word rows and masks."""

    def body(records, values):
        return pack_matrix(records, values, base=0, capacity=capacity, padded=padded)

    inputs = (records[None, :], values)
    physical, masks, words = fuse_function(
        body, inputs, name="decode_swa_sort_pack", interpret=interpret
    )(*inputs)
    return physical.reshape(-1), words, masks


def main_records_call(xs, *, page_size):
    selected, pages, starts = xs
    t, _ = selected.shape
    requests, pps = pages.shape
    padded_pps = (pps + 127) // 128 * 128

    def body(sel, table, boundaries):
        token = jnp.arange(t, dtype=jnp.int32)
        req = token_request_ids(boundaries, t)
        onehot = (req[:, None] == jnp.arange(requests)[None, :]).astype(jnp.bfloat16)
        table = jnp.pad(table, ((0, 0), (0, padded_pps - pps)))
        window = jnp.zeros((t, padded_pps), jnp.int32)
        # Four exact byte limbs preserve every INT32 page id, including -1.
        for shift in (0, 8, 16, 24):
            limb = ((table >> shift) & 255).astype(jnp.bfloat16)
            gathered = jnp.dot(onehot, limb, preferred_element_type=jnp.float32).astype(
                jnp.int32
            )
            window = window | (gathered << shift)
        valid = (sel >= 0) & (token[:, None] < boundaries[-1])
        logical = jnp.maximum(sel, 0)
        page = jnp.clip(logical // page_size, 0, pps - 1)
        physical = jnp.zeros_like(page)
        for c in range(padded_pps // 128):
            local = page - c * 128
            chunk = window[:, c * 128 : (c + 1) * 128]
            value = take_along(chunk, jnp.clip(local, 0, 127), axis=1)
            physical = jnp.where((local >= 0) & (local < 128), value, physical)
        records = jnp.where(valid, physical * page_size + logical % page_size, -1)
        return records, jnp.sum(valid, axis=1, keepdims=True, dtype=jnp.int32).T

    fused = fuse_function(body, xs, name="dsv41_main_records_matrix")

    def call(*xs):
        records, counts = fused(*xs)
        return records, counts.reshape(t)

    return call
