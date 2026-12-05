# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic operands of the DSpark draft (``draft.draft_call``) in the
kernel layouts, made on one host's mesh."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft, experts, mhc


def synthetic_experts(key, spec, layers: int, ranks: int):
    """Random stock-format expert arrays for every rank, made on device: u32
    words of random FP4 codes and FP32 block scales near the stock magnitudes."""
    shapes = spec.shapes(layers)
    out = {}
    for i, (name, (shape, dtype)) in enumerate(shapes.items()):
        k = jax.random.fold_in(key, i)
        full = (ranks, *shape)
        if dtype == jnp.uint32:
            value = jax.random.bits(k, full, jnp.uint32)
        else:
            value = jax.random.uniform(k, full, jnp.float32, 0.5, 1.0) * 2.0**-9
        out[name] = value
    # The stock arrays are zero past the logical intermediate.
    if spec.layout == "ep":
        pad = slice(spec.logical, spec.intermediate)
        w13 = out["w13"].at[..., pad].set(0)
        out["w13"] = w13.at[..., spec.intermediate + spec.logical :].set(0)
        rows = slice(spec.logical // experts.PACK, spec.intermediate // experts.PACK)
        out["w2"] = out["w2"].at[:, :, :, rows].set(0)
    if spec.layout == "tp":
        scales = jax.random.uniform(
            jax.random.fold_in(key, 99), out["w"].shape, jnp.float32, 0.5, 1.0
        )
        bits = jax.lax.bitcast_convert_type(scales * 2.0**-9, jnp.uint32)
        rows = jnp.asarray(experts.tp_scale_rows(spec))[:, None]
        out["w"] = jnp.where(rows, bits, out["w"])
    return out


def synthetic_moe(key, spec, layers: int, expert_layers: int, ranks: int):
    """Random MoE arrays in :meth:`moe.MoESpec.shapes` order: the router
    replicated, the shared expert and routed experts stacked by rank."""
    shapes = spec.shapes(layers, expert_layers)
    keys = jax.random.split(key, 8)
    h, e = spec.hidden, spec.experts
    out = {
        "router_w": (
            jax.random.normal(keys[0], (layers, h, e), jnp.float32) * 0.02
        ).astype(jnp.bfloat16),
        "router_b": jax.random.normal(keys[1], (layers, 1, e), jnp.float32) * 0.1,
    }
    for i, name in enumerate(("shared_w13", "shared_s13", "shared_w2", "shared_s2")):
        shape, dtype = shapes[name]
        full = (ranks, *shape)
        if dtype == jnp.float32:
            out[name] = (
                jax.random.uniform(keys[2 + i], full, jnp.float32, 0.5, 1.0) * 2.0**-11
            )
        else:
            out[name] = (jax.random.normal(keys[2 + i], full, jnp.float32) * 64).astype(
                dtype
            )
    routed = synthetic_experts(keys[6], spec.expert_spec, expert_layers, ranks)
    out |= {f"x_{name}": value for name, value in routed.items()}
    return [out[name] for name in shapes]


def synthetic_draft(spec, mesh, context: int, seed: int = 0):
    """Random operands of ``draft.draft_call`` in the kernel layouts: FP8
    codes with positive channel scales, BF16 tables, packed mixers, the MoE
    arrays of :func:`synthetic_moe`, SWA pools holding each request's window
    pages, acceptance ids with a random accepted count per request.
    Returns ``(args by name, max_position)``."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Config
    from vllm_torchtpu.megakernel.deepseek_v41.kernels.numerics import rope_table

    ranks = mesh.devices.size
    shard, rep = NamedSharding(mesh, P(mesh.axis_names[0])), NamedSharding(mesh, P())
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    max_position = context + 64
    shapes = draft.weight_shapes(spec, max_position)
    replicated = {"embed", "rope_pairs", "markov_w1", "router_w", "router_b"}

    def put(fn, name):
        return jax.jit(fn, out_shardings=rep if name in replicated else shard)()

    def packed_bf16(k, rows, cols, std):
        """BF16 [rows, 2 * cols] as u32 [rows, cols] (low | high << 16)."""

        def fn():
            v = (jax.random.normal(k, (rows, 2 * cols)) * std).astype(jnp.bfloat16)
            bits = jax.lax.bitcast_convert_type(v, jnp.uint16).astype(jnp.uint32)
            return bits[:, :cols] | (bits[:, cols:] << 16)

        return fn

    out = {}
    moe_arrays = dict(
        zip(
            spec.moe.shapes(draft.LAYERS),
            synthetic_moe(
                jax.random.fold_in(key, 99), spec.moe, draft.LAYERS, draft.LAYERS, ranks
            ),
        )
    )
    for i, (name, (shape, dtype)) in enumerate(shapes.items()):
        k = jax.random.fold_in(key, i)
        full = shape if name in replicated else (ranks, *shape)
        if name in moe_arrays:
            out[name] = moe_arrays[name]
        elif name == "embed":
            out[name] = put(packed_bf16(k, draft.VOCAB, 2560, 0.12), name).reshape(
                shape
            )
        elif name == "markov_w1":
            out[name] = put(packed_bf16(k, draft.VOCAB, 128, 0.5), name)
        elif name == "rope_pairs":
            table = rope_table(Config(), False, max_position)
            out[name] = jax.device_put(draft.rope_pairs(table), rep)
        elif name == "mhc_fn":
            fn = mhc.pack_mix_weight(
                (rng.standard_normal((24, 20480)) * 1e-2).astype(np.float32)
            )
            out[name] = jax.device_put(
                np.broadcast_to(fn, (ranks, *shape)).copy(), shard
            )
        elif name == "mhc_params":
            base = (rng.standard_normal(24) * 0.1).astype(np.float32)
            base[:4] += np.array([2.0, -1.0, -1.0, -1.0], np.float32)
            norm = (1 + 0.1 * rng.standard_normal(5120)).astype(jnp.bfloat16)
            one = mhc.pack_params(norm, np.array([0.5, 0.7, 0.9], np.float32), base)
            out[name] = jax.device_put(
                np.broadcast_to(one, (ranks, *shape)).copy(), shard
            )
        elif dtype == jnp.float8_e4m3fn:
            out[name] = put(
                lambda k=k, full=full, dtype=dtype: (
                    jax.random.normal(k, full) * 64
                ).astype(dtype),
                name,
            )
        elif dtype == jnp.float32:
            out[name] = put(
                lambda k=k, full=full: jax.random.uniform(k, full, jnp.float32, 0.5, 1)
                * 2.0**-12,
                name,
            )
        else:
            out[name] = put(
                lambda k=k, full=full, dtype=dtype: (
                    jax.random.normal(k, full) * 0.16
                ).astype(dtype),
                name,
            )
    b = spec.requests
    first = np.maximum(context - 7 - rng.integers(0, 64, b), 0).astype(np.int32)
    lo = np.maximum(first - 127, 0) // 64
    swa_cols = spec.attention.swa_columns
    pages = 1 + b * swa_cols
    swa_pages = (1 + np.arange(b * swa_cols)).astype(np.int32)
    targets = rng.integers(0, draft.VOCAB, (b, draft.VERIFY)).astype(np.int32)
    drafts = rng.integers(0, draft.VOCAB, (b, draft.BLOCK)).astype(np.int32)
    for r, a in enumerate(rng.integers(0, 6, b)):
        drafts[r, :a] = targets[r, :a]
    thresholds = np.zeros(8, np.int32)
    thresholds[: draft.BLOCK] = draft.rate_thresholds([0.8, 0.7, 0.6, 0.5, 0.4])
    out |= {
        "live": np.array([b], np.int32),
        "first": first,
        "targets": targets.reshape(-1),
        "drafts": drafts.reshape(-1),
        "thresholds": thresholds,
        "seed": np.array([7, 0], np.int32),
        "swa_pages": swa_pages,
        "swa_first": lo.astype(np.int32),
        "swa_min": np.zeros(b, np.int32),
        "prior": np.zeros(b * 3, np.int32),
        "mapped": np.zeros(b * draft.VERIFY, np.int32),
    }
    features = np.zeros((spec.verify_padded, draft.FEATURES), jnp.bfloat16)
    features[: spec.verify_rows] = rng.standard_normal(
        (spec.verify_rows, draft.FEATURES)
    ).astype(jnp.bfloat16)
    out |= {
        "features": features,
        "main_norm": np.ones((1, 5120), jnp.bfloat16),
        "gamma_q": np.ones((draft.LAYERS, 1280), jnp.bfloat16),
        "gamma_kv": np.ones((draft.LAYERS, 512), jnp.bfloat16),
        # The core's heads: this rank's 8, or all 64 on every rank (DP).
        "sink": jax.device_put(
            rng.standard_normal(
                (ranks, draft.LAYERS, 64 if spec.attention_kind == "dp8" else 8, 1)
            ).astype(np.float32),
            shard,
        ),
    }
    out["pools"] = jax.jit(
        lambda: jax.random.bits(
            jax.random.fold_in(key, 1000), (draft.LAYERS, pages, 128, 128), jnp.uint32
        ).view(jnp.int32)
        & 0x3FFF3FFF,
        out_shardings=rep,
    )()
    return out, max_position
