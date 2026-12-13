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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/qsa.py
#   at 473dda4acce94f0d133b73352ede6c9f9819a7f2.
#   Owned by models/qwen4_exp from this copy on.
"""QSA producers, RoPE and request-owned BF16 indexer state updates."""

import jax
import jax.numpy as jnp

from .. import envs
from . import qsa_glueb as glueb
from .rounding import bf16

# Served-setup options, set by the model plan through `configure` (defaults:
# the disaggregated / small-batch choice).
_OPTIONS = {
    # The gather-free indexer update (static group-member shifts + one-hot rows).
    "VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT": False,
}


def configure(**options) -> None:
    """Sets this module's served-setup options; unknown keys raise."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown qsa options: {sorted(unknown)}")
    _OPTIONS.update(options)


def gemma_norm(x, weight, norm_eps):
    x = x.astype(jnp.float32)
    return bf16(
        x
        * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + norm_eps)
        * (1 + weight.astype(jnp.float32))
    )


def _fma(a, b, c):
    product = a.astype(jnp.float32) * b.astype(jnp.float32)
    c = c.astype(jnp.float32)
    high = jax.lax.optimization_barrier(product + c)
    z = jax.lax.optimization_barrier(high - product)
    residual = (product - (high - z)) + (c - z)
    bits = jax.lax.bitcast_convert_type(high, jnp.uint32)
    tie = (bits & jnp.uint32(0xFFFF)) == jnp.uint32(0x8000)
    adjusted = jnp.where(
        tie & (residual > 0),
        jnp.nextafter(high, jnp.float32(jnp.inf)),
        jnp.where(
            tie & (residual < 0), jnp.nextafter(high, jnp.float32(-jnp.inf)), high
        ),
    )
    return bf16(adjusted)


def _rope_parts(x, positions, cache, rotary_dim):
    # Gather complete aligned rows before slicing the logical cos/sin values.
    # Folding the slice into the gather lowers to serial partial-row reads;
    # a [positions, 2, half] owner instead incurs a whole-table layout copy.
    rows = jax.lax.optimization_barrier(cache[positions])
    half = rotary_dim // 2
    cs = rows[:, :rotary_dim].reshape(len(x), 2, half).astype(jnp.float32)
    shape = (len(x),) + (1,) * (x.ndim - 2) + (half,)
    return (
        x[..., :half].astype(jnp.float32),
        x[..., half : 2 * half].astype(jnp.float32),
        cs[:, 0].reshape(shape),
        cs[:, 1].reshape(shape),
    )


def main_rope(x, positions, cache, rotary_dim):
    """Main rotary uses promoted BF16 trig and FP32 two-product arithmetic."""
    a, b, c, s = _rope_parts(x, positions, cache, rotary_dim)
    return jnp.concatenate(
        [bf16(a * c - b * s), bf16(b * c + a * s), x[..., rotary_dim:]], -1
    )


def index_rope(x, positions, cache, rotary_dim):
    """Frozen Triton3.8 contract B(a*c-B(b*s)), B(a*s+B(b*c))."""
    a, b, c, s = _rope_parts(x, positions, cache, rotary_dim)
    return jnp.concatenate(
        [
            _fma(a, c, -bf16(b * s)),
            _fma(a, s, bf16(b * c)),
            x[..., rotary_dim:],
        ],
        -1,
    )


def produce_kv(key, value, nk, positions, trig, norm_eps, rotary_dim):
    """Cached keys and values ``[T, kv_heads, D]`` from the k / v projections."""
    head_dim = nk.shape[0]
    key = key.reshape(len(key), key.shape[1] // head_dim, head_dim)
    value = value.reshape(len(value), value.shape[1] // head_dim, head_dim)
    key = main_rope(gemma_norm(key, nk, norm_eps), positions, trig, rotary_dim)
    # VLLM_TPU_QSA_PREFILL_BOUND_STAB: this layer's key norm bound for the
    # prefill attention traced next (no-op when the bound stabilizer is off).
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
        block_sparse_gqa_prefill as bsp,
    )

    bsp.trace_key_norm_bound(nk, head_dim)
    return key, value


def produce(
    qgate,
    key,
    value,
    index_qk,
    nq,
    nk,
    niq,
    positions,
    trig,
    norm_eps,
    rotary_dim,
    prefill_rows=False,
    *,
    iq_shard: tuple[jax.Array, int] | None = None,
    need_gate: bool = True,
):
    del prefill_rows
    head_dim, index_dim = nq.shape[0], niq.shape[0]
    qgate = qgate.reshape(len(qgate), qgate.shape[1] // (2 * head_dim), 2 * head_dim)
    gate = None
    if envs.VLLM_TPU_QSA_PREFILL_QPREP_FUSED:
        from . import qsa_qprep_fused as qpf

        if qpf.applies(len(qgate), qgate.shape[1], head_dim, rotary_dim):
            q, gate = qpf.fused_qprep(qgate, nq, positions, trig, norm_eps, rotary_dim)
    if gate is None:
        q = main_rope(
            gemma_norm(qgate[..., :head_dim], nq, norm_eps), positions, trig, rotary_dim
        )
    key, value = produce_kv(key, value, nk, positions, trig, norm_eps, rotary_dim)
    index_heads = index_qk.shape[1] // index_dim - 1
    if iq_shard is not None:
        iq_base, iq_rows = iq_shard
        iq_raw = jax.lax.dynamic_slice_in_dim(
            index_qk[:, :-index_dim], iq_base, iq_rows, 0
        )
        iq_pos = jax.lax.dynamic_slice_in_dim(positions, iq_base, iq_rows, 0)
    else:
        iq_raw = index_qk[:, :-index_dim]
        iq_pos = positions
    iq = index_rope(
        gemma_norm(
            iq_raw.reshape(len(iq_raw), index_heads, index_dim),
            niq,
            norm_eps,
        ),
        iq_pos,
        trig,
        rotary_dim,
    )
    if not need_gate:
        gate = jnp.zeros((1, 1, 1), dtype=qgate.dtype)
    elif gate is None:
        gate = qgate[..., head_dim:]
    return q, key, value, gate, iq, index_qk[:, -index_dim:]


def produce_main(
    qgate,
    key,
    value,
    nq,
    nk,
    positions,
    trig,
    norm_eps,
    rotary_dim,
    *,
    q_positions=None,
    q_only: bool = False,
):
    """``produce`` without the indexer: ``(q, key, value, gate)``, the same expressions.

    Used by ``VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE`` for a layer that attends another
    layer's selection and keeps no indexer state of its own.
    """
    head_dim = nq.shape[0]
    q_pos = positions if q_positions is None else q_positions
    if q_only:
        q = main_rope(gemma_norm(qgate, nq, norm_eps), q_pos, trig, rotary_dim)
        gate = jnp.zeros_like(q)
    else:
        qgate = qgate.reshape(
            len(qgate), qgate.shape[1] // (2 * head_dim), 2 * head_dim
        )
        gate = None
        if envs.VLLM_TPU_QSA_PREFILL_QPREP_FUSED:
            from . import qsa_qprep_fused as qpf

            if qpf.applies(len(qgate), qgate.shape[1], head_dim, rotary_dim):
                q, gate = qpf.fused_qprep(
                    qgate, nq, q_pos, trig, norm_eps, rotary_dim
                )
        if gate is None:
            q = main_rope(
                gemma_norm(qgate[..., :head_dim], nq, norm_eps),
                q_pos,
                trig,
                rotary_dim,
            )
            gate = qgate[..., head_dim:]
    key, value = produce_kv(key, value, nk, positions, trig, norm_eps, rotary_dim)
    return q, key, value, gate


_ROPE_DERIVED_LOGGED: set[tuple[int, int]] = set()


def _log_rope_derived(tokens: int, ratio: int) -> None:
    """Trace-time engagement line for ``VLLM_TPU_QSA_INDEX_ROPE_DERIVED``."""
    key = (tokens, ratio)
    if key in _ROPE_DERIVED_LOGGED:
        return
    _ROPE_DERIVED_LOGGED.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA index rope derived traced: %d rows, ratio %d "
        "(VLLM_TPU_QSA_INDEX_ROPE_DERIVED)",
        tokens,
        ratio,
    )


def log_rope_derived_bind(layer_prefix: str) -> str | None:
    """Bind-time engagement line for ``VLLM_TPU_QSA_INDEX_ROPE_DERIVED``."""
    if not envs.VLLM_TPU_QSA_INDEX_ROPE_DERIVED:
        return None
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA index rope derived bound: decision=ENGAGED layer=%s "
        "(VLLM_TPU_QSA_INDEX_ROPE_DERIVED=1)",
        layer_prefix,
    )
    return "ENGAGED"


def _token_metadata(count, starts, context, slots):
    t = jnp.arange(count, dtype=jnp.int32)
    req = jnp.minimum(jnp.sum(t[:, None] >= starts[None, 1:], axis=1), len(slots) - 1)
    logical = context[req] + t - starts[req]
    valid = (t < starts[-1]) & (slots[req] >= 0)
    return req, logical, valid


def quantize_kv(value, scale):
    """CUDA reshape_and_cache: scalar FP32 division and saturated E4M3 RNE."""
    encoded = value.astype(jnp.float32) / jnp.float32(scale)
    return jnp.clip(encoded, -448, 448).astype(jnp.float8_e4m3fn)


def _shift_clip(x, d: int):
    """``x[clip(t + d, 0, len(x) - 1)]`` for a static ``d``: slices and an edge
    repeat.
    """
    if d == 0 or len(x) == 0:
        return x
    d = max(-len(x), min(d, len(x)))
    if d > 0:
        return jnp.concatenate([x[d:], jnp.repeat(x[-1:], d, axis=0)])
    return jnp.concatenate([jnp.repeat(x[:1], -d, axis=0), x[:d]])


def _select_shift(x, phase, j: int, ratio: int):
    """``x[clip(t - phase[t] + j)]``: member ``j`` of token ``t``'s compression
    group.
    """
    out = _shift_clip(x, j)
    for p in range(1, ratio):
        mask = (phase == p).reshape((-1,) + (1,) * (x.ndim - 1))
        out = jnp.where(mask, _shift_clip(x, j - p), out)
    return out


def _onehot_rows(index, table):
    """``table[index]`` ([T, k] indices into [n, d]) as an exact one-hot product: one
    nonzero term per output, accumulated in f32 at full precision."""
    onehot = (index[..., None] == jnp.arange(table.shape[0])).astype(jnp.float32)
    out = jnp.einsum(
        "tkn,nd->tkd",
        onehot,
        table.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    return out.astype(table.dtype)


def complete_mask(valid, logical, ratio):
    """Tokens that complete their compression group (the step plan's
    ``complete`` site; ``_indexer_updates``)."""
    return valid & (logical % ratio == ratio - 1)


def _indexer_updates(
    raw,
    positions,
    ring,
    tags,
    norm_k,
    trig,
    starts,
    context,
    slots,
    compress_ratio,
    norm_eps,
    rotary_dim,
    rows_are_slots=False,
    prefill_rows=False,
    token_meta=None,
    step_plan=None,
):
    """``rows_are_slots``: request row ``r`` owns ring row ``r`` (``ring`` and
    ``tags`` hold one row per request and ``slots`` is ``r`` or -1, as in the
    pooled layer), so the whole-row ring gathers and the final scatter
    become selects.
    """
    count = len(raw)
    if token_meta is not None:
        req, logical, valid = token_meta
    else:
        req, logical, valid = _token_metadata(count, starts, context, slots)
    safe_slots = (
        jnp.arange(len(slots), dtype=jnp.int32)
        if rows_are_slots
        else jnp.maximum(slots, 0)
    )
    ratio = compress_ratio
    # Every allocated ring row holds history: position p lives in lane
    # p % rows. Keeping the newest `rows` (>= ratio) positions rather than
    # only `ratio` lets speculative verification reject tokens without
    # evicting the accepted members of the partial compression group that
    # the next step re-reads (see config.max_qsa_speculative_tokens).
    rows = ring.shape[1]
    group_start = logical // ratio * ratio
    members = group_start[:, None] + jnp.arange(ratio)[None]
    chunk_indices = starts[req, None] + members - context[req, None]
    first_index = starts[req] + group_start - context[req]
    if _OPTIONS["VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT"]:
        # Same values without per-token row gathers: a token's group members sit at
        # static
        # offsets -3..3 from it (selected by logical % ratio), and the ring / tag rows
        # come
        # from a one-hot product over the few (slot, lane) pairs.
        phase = logical % ratio
        current = jnp.stack(
            [_select_shift(raw, phase, j, ratio) for j in range(ratio)], axis=1
        )
        lane = safe_slots[req, None] * rows + members % rows
        previous = _onehot_rows(lane, ring.reshape(-1, ring.shape[-1]))
        old_position = _onehot_rows(
            (safe_slots[req] * rows + group_start % rows)[:, None],
            tags[..., 0].reshape(-1, 1),
        )[:, 0, 0]
        first_current = _select_shift(positions, phase, 0, ratio)
    elif glueb.ring_producer_applies(
        raw,
        ring,
        tags,
        ratio,
        prefill_rows,
        update_shift=bool(_OPTIONS["VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT"]),
    ):
        glueb.engaged(
            "G2",
            "ring update gathers in one producer kernel (%d rows, %d slots)",
            count,
            len(slots),
        )
        current, previous, old_position = glueb.ring_producer(
            raw, ring, tags, starts, context, safe_slots
        )
        first_current = positions[jnp.clip(first_index, 0, count - 1)]
    else:
        current = raw[jnp.clip(chunk_indices, 0, count - 1)]
        previous = ring[safe_slots[req, None], members % rows]
        old_position = tags[safe_slots[req], group_start % rows, 0]
        first_current = positions[jnp.clip(first_index, 0, count - 1)]
    previous = jnp.where((context[req] > 0)[:, None, None], previous, 0)
    joined = jnp.where(
        (chunk_indices >= starts[req, None])[..., None], current, previous
    )
    pooled = bf16(jnp.mean(joined.astype(jnp.float32), axis=1))
    first_position = jnp.where(first_index >= starts[req], first_current, old_position)
    if envs.VLLM_TPU_QSA_INDEX_ROPE_DERIVED:
        # Derive the group's first position from step positions (layer-invariant:
        # one trig gather per step).
        _log_rope_derived(count, ratio)
        first_position = positions - logical % ratio
    completed = index_rope(
        gemma_norm(pooled, norm_k, norm_eps),
        jnp.maximum(first_position, 0),
        trig,
        rotary_dim,
    )
    if step_plan is not None:
        complete = step_plan.site(
            "complete", lambda: complete_mask(valid, logical, ratio)
        )
    else:
        complete = valid & (logical % ratio == ratio - 1)

    # Exactly one scatter per request/lane: no duplicate-index last-writer race.
    lengths = starts[1:] - starts[:-1]
    end = context + lengths
    lanes = jnp.arange(rows)[None]
    last = end[:, None] - 1 - ((end[:, None] - 1 - lanes) % rows)
    local = starts[:-1, None] + last - context[:, None]
    old_ring = ring if rows_are_slots else ring[safe_slots]
    old_tags = tags if rows_are_slots else tags[safe_slots]
    old_ring = jnp.where((context > 0)[:, None, None], old_ring, 0)
    old_tags = jnp.where((context > 0)[:, None, None], old_tags, -1)
    new_lane = (last >= context[:, None]) & (last < end[:, None])
    rr = jnp.where(new_lane[..., None], raw[jnp.clip(local, 0, count - 1)], old_ring)
    pp = positions[jnp.clip(local, 0, count - 1)]
    tag_pairs = jnp.stack([pp, jnp.zeros_like(pp)], -1)
    tt = jnp.where(new_lane[..., None], tag_pairs, old_tags)
    live = (lengths > 0) & (slots >= 0)
    if rows_are_slots:
        ring = jnp.where(live[:, None, None], rr, ring)
        tags = jnp.where(live[:, None, None], tt, tags)
    else:
        dest = jnp.where(live, slots, ring.shape[0])
        ring = ring.at[dest].set(rr, mode="drop")
        tags = tags.at[dest].set(tt, mode="drop")
    return completed, complete, req, logical, ring, tags


def _update_indexer(
    raw,
    positions,
    compressed,
    ring,
    tags,
    norm_k,
    trig,
    starts,
    context,
    slots,
    compressed_table,
    compress_ratio,
    norm_eps,
    rotary_dim,
):
    if len(raw) == 0 or len(slots) == 0:
        return compressed, ring, tags
    completed, complete, req, logical, ring, tags = _indexer_updates(
        raw,
        positions,
        ring,
        tags,
        norm_k,
        trig,
        starts,
        context,
        slots,
        compress_ratio,
        norm_eps,
        rotary_dim,
    )
    groups_per_page = compressed.shape[1]
    cp = jnp.where(
        complete,
        compressed_table[req, logical // (groups_per_page * compress_ratio)],
        compressed.shape[0],
    )
    completed = jnp.pad(
        completed, ((0, 0), (0, compressed.shape[-1] - completed.shape[-1]))
    )
    compressed = compressed.at[
        cp, (logical // compress_ratio) % groups_per_page, 0
    ].set(completed, mode="drop")
    return compressed, ring, tags
