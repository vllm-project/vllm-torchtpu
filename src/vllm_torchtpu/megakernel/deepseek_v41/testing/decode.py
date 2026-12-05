# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic inputs of the decode step (stack + commit) on one host's mesh:
full-size dummy weights in the kernel layouts, step scalars and pools."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    commit,
    engram,
    experts,
    mhc,
    stack,
)

BF16, F32, FP8, I32, U32 = (
    jnp.bfloat16,
    jnp.float32,
    jnp.float8_e4m3fn,
    jnp.int32,
    jnp.uint32,
)
AXIS = "x"


COMPRESSED_VOCAB = 99092
ENGRAM_VOCAB = 16_000_000  # Engram table rows before bucketing


def make_mesh() -> Mesh:
    devices = sorted(jax.devices(), key=lambda d: d.id)
    return Mesh(np.array(devices), (AXIS,))


def engram_geometry(ranks: int, vocab: int = ENGRAM_VOCAB):
    """The Engram tables of ``vocab`` rows and the HBM table's line count per
    rank and layer."""
    tables = engram.layout_tables((1, 14), vocab, COMPRESSED_VOCAB)
    cols = engram.COLUMNS // ranks
    lines = max(
        -(-tables.shard_rows(layer, r, cols) * engram.ROW_WORDS // engram.LANES) + 1
        for r in range(ranks)
        for layer in range(2)
    )
    # Whole (8, 128) tiles: a ragged second-minor dimension makes XLA relayout
    # the whole table into the kernel's tiled layout on every call.
    return tables, -(-lines // 8) * 8


def engram_modes(
    spec: stack.StackSpec, modes, vocab: int = ENGRAM_VOCAB
) -> list[stack.StackSpec]:
    """``spec`` once per Engram table placement in ``modes`` ("hbm", "host")."""
    tables, _ = engram_geometry(spec.ranks, vocab)
    host_rows = engram.HostTableSpec.of(tables, spec.ranks).layer_rows
    return [
        dataclasses.replace(
            spec,
            engram_tables=mode,
            engram_host_rows=host_rows if mode == "host" else (),
        )
        for mode in modes
    ]


def host_engram_table(spec: stack.StackSpec, mesh: Mesh, hbm_table) -> jax.Array:
    """The rows of the [ranks, 2, lines, 128] HBM-form table as every rank's
    host tiles (engram.HostTableSpec), one [ranks * tiles, 1024] int32 array
    in pinned host memory split over the mesh: the same bits either way."""
    host = spec.engram_host
    words = np.asarray(hbm_table).reshape(spec.ranks, 2, -1)
    out = np.zeros((spec.ranks, host.tiles, engram.HOST_TILE_WORDS), np.int32)
    for r in range(spec.ranks):
        for layer in range(2):
            rows = host.layer_rows[layer]
            row_words = words[r, layer, : rows * engram.ROW_WORDS].view(np.uint32)
            tiles = engram.tiles_of_words(row_words.reshape(rows, -1))
            base = host.bases[layer]
            out[r, base : base + len(tiles)] = tiles
    sharding = NamedSharding(mesh, P(AXIS), memory_kind="pinned_host")
    return jax.device_put(out.reshape(-1, engram.HOST_TILE_WORDS), sharding)


def _fp8(key, shape):
    """Finite E4M3 values of magnitude up to 1.875 (exponent MSB cleared)."""
    bits = jax.random.bits(key, shape, jnp.uint8) & jnp.uint8(0xBF)
    return lax.bitcast_convert_type(bits, FP8)


def _expert_blob(key, shape, spec, scale_value):
    """Random FP4 words with FP32 block scales in the scale rows of expert-TP
    blobs."""
    k1, k2 = jax.random.split(key)
    bits = jax.random.bits(k1, shape, U32)
    scales = jax.random.uniform(k2, shape, F32, 0.5, 1.0) * scale_value
    rows = jnp.asarray(experts.tp_scale_rows(spec))[:, None]
    return jnp.where(rows, lax.bitcast_convert_type(scales, U32), bits)


def _mhc_params(spec: stack.StackSpec) -> np.ndarray:
    rng = np.random.default_rng(7)
    blocks = []
    for _ in range(2 * spec.layers + 1):
        base = rng.standard_normal(mhc.MIXES) * 0.1
        base[8:24] += 2.0 * np.eye(4).reshape(-1)  # comb near identity
        blocks.append(
            mhc.pack_params(
                rng.uniform(0.5, 1.5, mhc.HIDDEN), np.array([0.5, 0.7, 0.9]), base
            )
        )
    return np.stack(blocks)


def _first_table(spec: stack.StackSpec) -> np.ndarray:
    lines = spec.weight_shapes()["first_table"][0][0]
    row = np.zeros(mhc.FIRST_COLUMNS, np.float32)
    row[mhc.FIRST_POST : mhc.FIRST_POST + 4] = 1.0
    row[mhc.FIRST_COMB : mhc.FIRST_COMB + 16] = np.eye(4).reshape(-1) * 0.7 + 0.075
    row[mhc.FIRST_PRE : mhc.FIRST_PRE + 4] = 0.25
    row[mhc.FIRST_RMS] = 50.0
    return np.tile(row, (lines, 4)).astype(np.float32)


def _rope_pairs(spec: stack.StackSpec) -> np.ndarray:
    """The SWA (theta 10000) and compressed (YaRN) RoPE tables, paired."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import config, numerics

    cfg = config.Config()
    tables = [
        numerics.rope_table(cfg, compressed, spec.rope_positions)
        for compressed in (False, True)
    ]
    return np.stack([t.reshape(-1, 2 * t.shape[1]) for t in tables])


def dummy_weights(spec: stack.StackSpec, mesh: Mesh, seed: int = 0, only=None) -> dict:
    """Every weight of ``spec.weight_shapes()`` at full size, made on device:
    sharded families as [ranks, ...] split over the mesh, the rest replicated
    (``only(name)`` selects a subset)."""
    ranks = spec.ranks
    sharded = NamedSharding(mesh, P(AXIS))
    replicated = NamedSharding(mesh, P())
    root = jax.random.key(seed)
    out = {}
    for i, (name, (shape, dtype, is_sharded)) in enumerate(
        spec.weight_shapes().items()
    ):
        if only is not None and not only(name):
            continue
        key = jax.random.fold_in(root, i)
        full = (ranks, *shape) if is_sharded else shape
        sharding = sharded if is_sharded else replicated

        def make(key, name=name, full=full, dtype=dtype, shape=shape):
            if name == "mhc_params":
                return jnp.asarray(_mhc_params(spec))
            if name == "first_table":
                return jnp.asarray(_first_table(spec))
            if name == "rope_pairs":
                return jnp.asarray(_rope_pairs(spec))
            if name == "attn_params":
                block = np.zeros((stack.ATTN_PARAM_ROWS, stack.LANES), np.float32)
                block[:14] = 1.0  # q_norm, kv_norm weights
                block[16:24] = 0.5  # this rank's 8 sinks
                block[24:88, 0] = 0.5  # all 64 sinks (dp8)
                return jnp.broadcast_to(jnp.asarray(block), full)
            if name == "token_map":
                return jax.random.randint(key, full, 0, COMPRESSED_VOCAB, I32)
            if name == "engram_table":
                bits = jax.random.bits(key, full, U32) & jnp.uint32(0x3E3E3E3E)
                return lax.bitcast_convert_type(bits, I32)
            if name == "embed":
                halves = jax.random.normal(key, (*full, 2), F32) * 0.5
                pairs = lax.bitcast_convert_type(halves.astype(BF16), jnp.uint16)
                return lax.bitcast_convert_type(pairs, U32)
            if name == "x_w":
                return _expert_blob(key, full, spec.experts, 2.0**-9)
            if jnp.issubdtype(dtype, jnp.integer):
                return jax.random.bits(key, full, dtype)
            if dtype == FP8:
                return _fp8(key, full)
            if (
                name.endswith("_s")
                or name.startswith("shared_s")
                or name.endswith("wkv_s")
            ):
                fan_in = {
                    "qa_s": 5120,
                    "qb_s": 1280,
                    "wa_s": 4096,
                    "wb_s": 1024,
                    "idx_s": 1280,
                    "shared_s13": 5120,
                    "shared_s2": 288,
                    "engram_wkv_s": 6144,
                }.get(name, 1024)
                return jnp.full(full, 1.0 / np.sqrt(fan_in), F32)
            if name in ("x_w1s", "x_w2s"):
                return jax.random.uniform(key, full, F32, 0.5, 1.0) * 2.0**-9
            if name == "engram_qk":
                return jnp.ones(full, F32)
            if name == "router_b":
                return jnp.zeros(full, F32)
            if dtype == BF16:
                std = 0.01 if name == "mhc_fn" else 0.02
                return (jax.random.normal(key, full, F32) * std).astype(BF16)
            return jax.random.normal(key, full, dtype)

        if name == "rope_pairs":  # built eagerly on the device (stock bits)
            out[name] = jax.device_put(_rope_pairs(spec), sharding)
            continue
        out[name] = jax.jit(make, out_shardings=sharding)(key)
    jax.block_until_ready(out)
    return out


def weight_bytes(weights: dict) -> int:
    return sum(int(np.prod(w.shape)) * w.dtype.itemsize for w in weights.values())


def step_inputs(
    spec: stack.StackSpec,
    context: int,
    seed: int = 0,
    engram_vocab: int = ENGRAM_VOCAB,
) -> dict:
    """Host-side step scalars for ``spec.requests`` requests at ``context``
    tokens, ``spec.group`` consecutive rows each (replicated; ``rank`` and
    ``engram_consts`` are per rank)."""
    rng = np.random.default_rng(seed)
    t, p, g, nreq = spec.rows, spec.padded, spec.group, spec.requests
    starts = (context - 1 + np.arange(nreq) % 7).astype(np.int32)
    ids = np.zeros(p, np.int32)
    ids[:t] = rng.integers(0, spec.vocab, t)
    positions = np.full(p, -1, np.int32)
    positions[:t] = (starts[:, None] + np.arange(g)).reshape(-1)
    lengths = np.where(positions >= 0, positions + 1, 0).astype(np.int32)
    first = (np.maximum(starts - 128, 0) // 64).astype(np.int32)
    swa_pages = (
        (1 + np.arange(nreq)[:, None] * spec.swa_columns + np.arange(spec.swa_columns))
        .reshape(-1)
        .astype(np.int32)
    )
    # Every 256-token block of request b maps to one of its 8 pool pages
    # (1 + 8b + c % 8): the recent records and this step's land on distinct
    # real pages; page 0 is the null page.
    per = stack.RECORD_PAGES_PER_REQUEST
    blocks = np.zeros((nreq, spec.block_columns), np.int32)
    for b in range(nreq):
        blocks[b] = 1 + per * b + np.arange(spec.block_columns) % per
    row_request = np.minimum(np.arange(p) // g, nreq - 1).astype(np.int32)
    prior = rng.integers(0, COMPRESSED_VOCAB, 3 * nreq).astype(np.int32)
    keep = np.zeros(p, np.int32)
    keep[:t] = 1
    # The indexer's page tables: each request's blocks, one row per indexer
    # request slot (padding slots: the null page).
    pages = {}
    for ratio in (2, 1):
        table = np.zeros((spec.index_slots, spec.index_pages(ratio)), np.int32)
        width = min(spec.block_columns, table.shape[1])
        table[:nreq, :width] = blocks[:, :width]
        pages[ratio] = table
    tables, _ = engram_geometry(spec.ranks, engram_vocab)
    return {
        "rank": np.arange(spec.ranks, dtype=np.int32)[:, None],
        "ids": ids,
        "positions": positions,
        "lengths": lengths,
        "swa_pages": swa_pages,
        "swa_first": first,
        "blocks": blocks.reshape(-1),
        "row_request": row_request,
        "chunk_start": starts.copy(),
        "prior": prior,
        "keep": keep,
        # Mesh rank r holds Engram column shard shard_of_rank[r].
        "engram_consts": tables.rank_constants(spec.ranks)[list(spec.shard_of_rank)],
        "live": np.array([nreq], np.int32),
        "swa_min": np.zeros(nreq, np.int32),
        "ring_base": (np.arange(nreq) * commit.RING_ROWS).astype(np.int32),
        "index_pages_r2": pages[2],
        "index_pages_r1": pages[1],
    }


CACHE_POOLS = {
    "swa_pool": "swa",
    "record_pool": "records",
    "record_scale_pool": "scales",
    "index_key_pool": "index_keys",
    "ring_pool": "rings",
}


# Step inputs passed as (HBM) cache operands after the pools.
TABLES = ("index_pages_r2", "index_pages_r1")


PER_RANK = ("rank", "engram_consts")


def fresh_pools(cspec: commit.CommitSpec, mesh: Mesh, seed: int = 1) -> dict:
    """Zero pools, except the index keys: small finite E4M3 words and
    positive FP32 scales (bits masked to 0x3E3E3E3E), so the indexer scores
    distinct values; every rank holds the same pages (replicated KV)."""
    sharding = NamedSharding(mesh, P(AXIS))
    out = {}
    for name, (shape, dtype) in cspec.pool_shapes().items():
        full = (cspec.ranks, *shape)

        def make(full=full, dtype=dtype, name=name):
            if name != "index_keys":
                return jnp.zeros(full, dtype)
            # Replicated KV: the same pages on every rank (the dcp / rows
            # indexer modes score parts of the step on different ranks).
            bits = jax.random.bits(jax.random.key(seed), full[1:], U32)
            words = lax.bitcast_convert_type(bits & jnp.uint32(0x3E3E3E3E), I32)
            return jnp.broadcast_to(words, full)

        out[name] = jax.jit(make, out_shardings=sharding)()
    return out


def device_scalars(inputs: dict, mesh: Mesh) -> dict:
    out = {}
    for k, v in inputs.items():
        spec = P(AXIS) if k in PER_RANK else P()
        out[k] = jax.device_put(jnp.asarray(v), NamedSharding(mesh, spec))
    return out
