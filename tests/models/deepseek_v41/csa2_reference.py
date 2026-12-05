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
"""Attention references and inputs for CSA2 prefill and decode validation."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax import lax


def prefill_reference(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    swa_kv: jax.Array | tuple[jax.Array, jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope: jax.Array,
    *,
    swa_metadata: jax.Array,
    main_lengths: jax.Array,
    swa_bounds: jax.Array | None = None,
    scale: float = 512**-0.5,
) -> jax.Array:
    """Independent attention math for validating either SWA visibility mode."""
    banks = swa_kv if isinstance(swa_kv, tuple) else (swa_kv,)
    pages, bounds, lengths = swa_metadata, swa_bounds, main_lengths
    tokens = q.shape[0]
    request = jnp.minimum(
        jnp.searchsorted(starts[1:], jnp.arange(tokens), side="right"),
        pages.shape[0] - 1,
    )
    page_size = banks[0].shape[1]
    left = jnp.maximum(0, positions - 127) if bounds is None else bounds[request, 0]
    right = positions + 1 if bounds is None else bounds[request, 1]
    keys = left[:, None] + jnp.arange(128 if bounds is None else 192)
    columns = (keys - pages[request, 0, None]) // page_size
    valid = (keys < right[:, None]) & (keys >= pages[request, 1, None])
    valid &= (columns >= 0) & (columns < pages.shape[1] - 2)
    columns = jnp.clip(columns, 0, pages.shape[1] - 3)
    page_ids = pages[request[:, None], columns + 2]
    swa = banks[0][jnp.clip(page_ids, 0, banks[0].shape[0] - 1), keys % page_size]
    if len(banks) == 2:
        high = banks[1][
            jnp.clip(page_ids - banks[0].shape[0], 0, banks[1].shape[0] - 1),
            keys % page_size,
        ]
        swa = jnp.where((page_ids < banks[0].shape[0])[..., None], swa, high)
    swa = jnp.where(valid[..., None], swa, 0)
    bits = (words[:, :, None, :] >> (8 * jnp.arange(4))[None, None, :, None]).astype(
        jnp.uint8
    )
    main = lax.bitcast_convert_type(bits, jnp.float8_e4m3fn).astype(jnp.bfloat16)
    main = main.reshape(tokens, 512, 512)
    main_logits = jnp.einsum(
        "thd,tkd->thk", q, main, preferred_element_type=jnp.float32
    )
    main_logits *= scales[:, None, :] * scale
    main_logits = jnp.where(
        jnp.arange(512) < lengths[:, None, None], main_logits, -jnp.inf
    )
    swa_logits = (
        jnp.einsum("thd,tkd->thk", q, swa, preferred_element_type=jnp.float32) * scale
    )
    swa_logits = jnp.where(valid[:, None, :], swa_logits, -jnp.inf)
    logits = jnp.concatenate((main_logits, swa_logits), axis=-1)
    maximum = jnp.maximum(logits.max(axis=-1, keepdims=True), sink[None, :, None])
    weights = jnp.exp(logits - maximum)
    weights /= weights.sum(axis=-1, keepdims=True) + jnp.exp(
        sink[None, :, None] - maximum
    )
    main_p = (weights[:, :, :512] * scales[:, None, :]).astype(jnp.bfloat16)
    swa_p = weights[:, :, 512:].astype(jnp.bfloat16)
    output = jnp.einsum(
        "thk,tkd->thd", main_p, main, preferred_element_type=jnp.float32
    )
    output += jnp.einsum("thk,tkd->thd", swa_p, swa, preferred_element_type=jnp.float32)
    tail = output[:, :, 384:]
    tail = (
        tail * rope[:, None, 0, :]
        + tail[:, :, jnp.arange(128) ^ 1] * rope[:, None, 1, :]
    )
    output = jnp.concatenate((output[:, :, :384], tail), axis=-1).astype(jnp.bfloat16)
    return jnp.where((jnp.arange(tokens) < starts[-1])[:, None, None], output, 0)


def make_decode_inputs(
    batch=48, num_tokens=128, heads=64, varied_counts=False, page_size=64
):
    """Paged CSA2 decode inputs: every alignment, early context, own tables."""
    rng = np.random.default_rng(83)
    total = batch * num_tokens

    def random(shape):
        return (rng.standard_normal(shape, dtype=np.float32) * 0.2).astype(
            ml_dtypes.bfloat16
        )

    words = np.empty((total, 512, 128), np.int32)
    for start in range(0, total, 32):
        stop = min(start + 32, total)
        fp8 = (
            rng.standard_normal((stop - start, 512, 4, 128), dtype=np.float32) * 4
        ).astype(ml_dtypes.float8_e4m3fn)
        bits = fp8.view(np.uint8).astype(np.uint32)
        words[start:stop] = np.bitwise_or.reduce(
            bits << (8 * np.arange(4, dtype=np.uint32))[None, None, :, None], axis=2
        ).view(np.int32)
    # Exercise early context, every alignment, and independent page tables.
    first = 2048 + (np.arange(batch, dtype=np.int32) * 31) % page_size
    if varied_counts:
        first[: min(batch, 3)] = np.array([0, 126, 191], np.int32)[: min(batch, 3)]
    left = np.maximum(0, first - 127)
    base = left // page_size * page_size
    columns = (127 + num_tokens + 2 * (page_size - 1)) // page_size
    ids = rng.permutation(np.arange(1, batch * columns + 1, dtype=np.int32))
    swa = random((1 + batch * columns, page_size, 512))
    swa[0] = 0
    angles = rng.standard_normal((total, 64), dtype=np.float32)
    rope = np.stack(
        (
            np.repeat(np.cos(angles), 2, axis=1),
            np.repeat(np.sin(angles), 2, axis=1)
            * np.tile(np.array([1, -1], np.float32), 64),
        ),
        axis=1,
    )
    counts = (
        np.resize(np.array([0, 1, 17, 127, 511, 512], np.int32), total)
        if varied_counts
        else np.full(total, 512, np.int32)
    )
    minimum = np.maximum(left, first - 80) if varied_counts else left
    return dict(
        q=random((total, heads, 512)),
        main_kv=words,
        main_kv_scale=rng.uniform(0.01, 0.025, (total, 512)).astype(np.float32),
        swa_kv=swa,
        starts=np.arange(batch + 1, dtype=np.int32) * num_tokens,
        positions=(first[:, None] + np.arange(num_tokens, dtype=np.int32)).reshape(-1),
        sink=np.linspace(-1, 1, heads, dtype=np.float32),
        rope_cache=rope,
        swa_metadata=np.column_stack(
            (base, minimum, ids.reshape(batch, columns))
        ).astype(np.int32),
        main_lengths=counts,
    )


def decode_reference(inputs, token_ids):
    """Float32 NumPy attention for ``token_ids`` of ``make_decode_inputs``."""
    result = []
    for token in token_ids:
        seq = np.searchsorted(inputs["starts"], token, side="right") - 1
        words = inputs["main_kv"][token].view(np.uint32)
        bits = np.stack([(words >> (8 * g)).astype(np.uint8) for g in range(4)], 1)
        main = bits.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(512, 512)
        main *= inputs["main_kv_scale"][token, :, None]
        main = main[: inputs["main_lengths"][token]]
        table = inputs["swa_metadata"][seq]
        swa = inputs["swa_kv"][table[2:]].astype(np.float32).reshape(-1, 512)
        position = int(inputs["positions"][token])
        keys = table[0] + np.arange(swa.shape[0])
        visible = (keys >= max(0, position - 127, table[1])) & (keys <= position)
        values = np.concatenate((main, swa[visible]))
        logits = inputs["q"][token].astype(np.float32) @ values.T / np.sqrt(512)
        maximum = np.maximum(np.max(logits, axis=1), inputs["sink"])
        weights = np.exp(logits - maximum[:, None])
        weights /= (weights.sum(axis=1) + np.exp(inputs["sink"] - maximum))[:, None]
        expected = weights @ values
        tail = expected[:, 384:].copy()
        expected[:, 384:] = (
            tail * inputs["rope_cache"][token, 0]
            + tail[:, np.arange(128) ^ 1] * inputs["rope_cache"][token, 1]
        )
        result.append(expected)
    return np.stack(result)
