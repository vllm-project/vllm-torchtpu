# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic dummy checkpoint-format weights and their stock forms."""

from __future__ import annotations

import zlib

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Config
from vllm_torchtpu.megakernel.deepseek_v41.kernels.numerics import (
    E2M1_VALUES,
    FP8_MAX,
    quantize_fp4_blocks,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.weights import (
    Family,
    families,
    stock_shardings,
    stock_weights,
)


def _key(seed: int, name: str) -> jax.Array:
    return jax.random.fold_in(jax.random.PRNGKey(seed), zlib.crc32(name.encode()))


def _block_exponents(amax: jax.Array, limit: float) -> jax.Array:
    """Smallest power-of-two exponent with ``amax / 2**e <= limit``."""
    tiny = jnp.finfo(jnp.float32).tiny
    return jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(amax, tiny) / limit)), -126, 127)


def quantize_fp8(values: jax.Array, block: int) -> tuple[jax.Array, jax.Array]:
    """FP32 ``[..., N, K]`` -> E4M3 and UE8M0 ``block x block`` exponents."""
    *lead, n, k = values.shape
    tiles = values.reshape(*lead, n // block, block, k // block, block)
    amax = jnp.max(jnp.abs(tiles), axis=(-3, -1))
    exponent = _block_exponents(amax, FP8_MAX)
    scaled = tiles / jnp.exp2(exponent)[..., :, None, :, None]
    weight = scaled.reshape(values.shape).astype(jnp.float8_e4m3fn)
    return weight, (exponent + 127).astype(jnp.uint8)


def quantize_fp8_rows(values: jax.Array, block: int) -> tuple[jax.Array, jax.Array]:
    """FP32 ``[..., N, K]`` -> E4M3 and UE8M0 exponents per ``1 x block``."""
    *lead, n, k = values.shape
    groups = values.reshape(*lead, n, k // block, block)
    exponent = _block_exponents(jnp.max(jnp.abs(groups), -1), FP8_MAX)
    scaled = groups / jnp.exp2(exponent)[..., None]
    weight = scaled.reshape(values.shape).astype(jnp.float8_e4m3fn)
    return weight, (exponent + 127).astype(jnp.uint8)


def quantize_fp4(values: jax.Array, block: int) -> tuple[jax.Array, jax.Array]:
    """FP32 ``[..., N, K]`` -> packed E2M1 bytes and E8M0 exponents per block."""
    *lead, n, k = values.shape
    groups = values.reshape(*lead, n, k // block, block)
    exponent = _block_exponents(jnp.max(jnp.abs(groups), -1), E2M1_VALUES[-1])
    scaled = (groups / jnp.exp2(exponent)[..., None]).reshape(values.shape)
    midpoints = jnp.asarray(
        [(a + b) / 2 for a, b in zip(E2M1_VALUES, E2M1_VALUES[1:])], jnp.float32
    )
    codes = jnp.sum(jnp.abs(scaled)[..., None] > midpoints, -1).astype(jnp.uint8)
    codes = codes | jnp.where(scaled < 0, 8, 0).astype(jnp.uint8)
    pairs = codes.reshape(*lead, n, k // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    weight = jax.lax.bitcast_convert_type(packed, jnp.int8)
    return weight, (exponent + 127).astype(jnp.uint8)


def _mhc_constants(cfg: Config, stem: str, key: jax.Array) -> jax.Array:
    """Bases and scales of a trained-looking mixer.

    Pre picks one dominant copy, post sits near 2 * sigmoid(-1) and comb near
    the identity, so the copies mix weakly and stay distinct.
    """
    hc = cfg.hc
    if stem.endswith("_scale"):
        return jnp.asarray([0.1, 0.05, 0.2], jnp.float32)
    pick, noise = jax.random.split(key)
    pre = jnp.full((hc,), -3.0).at[jax.random.randint(pick, (), 0, hc)].set(2.8)
    post = jnp.full((hc,), -1.0)
    comb = jnp.where(jnp.eye(hc, dtype=bool), 2.5, -3.0).reshape(-1)
    base = jnp.concatenate((pre, post, comb))
    return base + 0.2 * jax.random.normal(noise, base.shape)


def dummy_family(cfg: Config, stem: str, family: Family, seed: int = 0) -> dict:
    """Checkpoint-format tensors of one family, deterministic in ``stem``."""
    key = _key(seed, stem)
    if "hc_" in stem and not stem.endswith("_fn"):
        return {stem: _mhc_constants(cfg, stem, key)}
    shape = family.shape
    values = family.mean + family.std * jax.random.normal(key, shape, jnp.float32)
    if family.format == "fp8":
        weight, scale = quantize_fp8(values, cfg.block)
    elif family.format == "fp8_rows":
        weight, scale = quantize_fp8_rows(values, cfg.block)
    elif family.format == "fp4":
        weight, scale = quantize_fp4(values, cfg.block)
    else:
        dtype = jnp.bfloat16 if family.format == "bf16" else jnp.float32
        return {stem: values.astype(dtype)}
    return {f"{stem}.weight": weight, f"{stem}.scale": scale}


def dummy_weights(cfg: Config, seed: int = 0, include=None) -> dict[str, jax.Array]:
    """Every backbone tensor, or the stems ``include(stem)`` accepts."""
    out = {}
    for stem, family in families(cfg).items():
        if include is None or include(stem):
            out.update(dummy_family(cfg, stem, family, seed))
    return out


def _dummy_stock_experts(cfg: Config, seed: int, prefix: str, count: int, first):
    """``count`` experts from ``first`` drawn directly in the stock FP4 form."""
    families_ = families(cfg)
    inter, padded = cfg.expert_hidden, cfg.expert_padded
    std13 = families_[prefix + "experts.w1"].std
    std2 = families_[prefix + "experts.w2"].std

    def draw(e):
        key = jax.random.fold_in(_key(seed, prefix + "experts"), e)
        up, down = jax.random.split(key)
        columns = jnp.arange(2 * padded) % padded < inter
        w13 = std13 * jax.random.normal(up, (cfg.hidden, 2 * padded), jnp.float32)
        w13 = jnp.where(columns, w13, 0.0)
        w2 = std2 * jax.random.normal(down, (padded, cfg.hidden), jnp.float32)
        w2 = jnp.where((jnp.arange(padded) < inter)[:, None], w2, 0.0)
        return (
            *quantize_fp4_blocks(w13, cfg.fp4_block),
            *quantize_fp4_blocks(w2, cfg.w2_block),
        )

    w13, w13_scale, w2, w2_scale = jax.lax.map(draw, first + jnp.arange(count))
    return {
        f"{prefix}experts.w13.weight": w13,
        f"{prefix}experts.w13.weight_scale": w13_scale,
        f"{prefix}experts.w2.weight": w2,
        f"{prefix}experts.w2.weight_scale": w2_scale,
    }


def _dummy_engram_table(cfg: Config, seed: int, stem: str, rows: int, first, chunk):
    """``rows`` table rows from ``first``, drawn ``chunk`` rows at a time."""
    std = families(cfg)[stem].std

    def draw(c):
        key = jax.random.fold_in(_key(seed, stem), c)
        shape = (chunk, cfg.engram_head_dim)
        return quantize_fp8_rows(std * jax.random.normal(key, shape), cfg.block)

    weight, scale = jax.lax.map(draw, first // chunk + jnp.arange(rows // chunk))
    return {
        f"{stem}.weight": weight.reshape(rows, -1),
        f"{stem}.scale": scale.reshape(rows, -1),
    }


def dummy_stock_weights(
    cfg: Config, seed: int = 0, mesh: Mesh | None = None, table_chunk: int = 1 << 16
) -> dict[str, jax.Array]:
    """Dummy weights in the stock formats, for any size.

    Dense families are drawn in checkpoint format and converted
    (``stock_weights``); routed experts are drawn as Gaussians in the stock
    K-major layout and quantized Four-Over-Six; Engram tables are drawn in
    ``table_chunk``-row pieces and padded to whole pieces on every device. With
    ``mesh`` both are generated where ``stock_shardings`` places them and the
    rest is replicated.
    """
    devices = 1 if mesh is None else mesh.devices.size
    checkpoint = {}
    for stem, family in families(cfg).items():
        if ".ffn.experts." not in stem and not stem.endswith("engram.embed"):
            checkpoint.update(dummy_family(cfg, stem, family, seed))
    out = stock_weights(cfg, checkpoint)
    if mesh is not None:
        out = jax.device_put(out, stock_shardings(mesh, out))
    (axis,) = (None,) if mesh is None else mesh.axis_names

    def generate(local, count, outputs):
        if mesh is None:
            return local(0)
        function = jax.shard_map(
            lambda: local(jax.lax.axis_index(axis) * count),
            mesh=mesh,
            in_specs=(),
            out_specs={name: P(axis) for name in outputs},
            check_vma=False,
        )
        return jax.jit(function)()

    for spec in cfg.layer_specs:
        prefix = f"layers.{spec.layer}.ffn."
        count = cfg.experts // devices
        names = [
            f"{prefix}experts.{n}"
            for n in ("w13.weight", "w13.weight_scale", "w2.weight", "w2.weight_scale")
        ]
        out.update(
            generate(
                lambda first, p=prefix, c=count: _dummy_stock_experts(
                    cfg, seed, p, c, first
                ),
                count,
                names,
            )
        )
        if spec.engram:
            stem = f"layers.{spec.layer}.engram.embed"
            rows = cfg.engram_num_embeddings[cfg.engram_layers.index(spec.layer)]
            per_device = -(-rows // (devices * table_chunk)) * table_chunk
            out.update(
                generate(
                    lambda first, s=stem, n=per_device: _dummy_engram_table(
                        cfg, seed, s, n, first, table_chunk
                    ),
                    per_device,
                    [f"{stem}.weight", f"{stem}.scale"],
                )
            )
    return out
