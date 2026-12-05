# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint-format weights, the stock conversion and shards.

Checkpoint format keeps the release's names and bytes with one change: routed
experts are stacked, ``layers.{i}.ffn.experts.w1.weight`` ``[E, ...]`` holding
``layers.{i}.ffn.experts.{e}.w1.weight``. Dtypes: FP8 weights
``float8_e4m3fn``, E8M0 scales ``uint8`` exponent bytes, packed E2M1 pairs
``int8`` (element 2i in the low nibble), BF16 and FP32 tensors as stored.
``stock_weights`` converts them to the formats the stock TPU serving path
computes with, which the reference and the kernels consume.
"""

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from .config import Config
from .numerics import (
    dequant_fp4,
    dequant_fp8,
    quantize_channels,
    quantize_fp4_blocks,
)


@dataclass(frozen=True)
class Family:
    """One checkpoint tensor, or an FP8/MXFP4 ``.weight`` with its ``.scale``.

    ``mean`` and ``std`` are the dummy generator's dequantized magnitudes.
    """

    format: str  # "fp8" (32x32 scales), "fp8_rows" (1x32), "fp4", "bf16", "f32"
    shape: tuple[int, ...]
    std: float
    mean: float = 0.0

    def tensors(self, stem: str, block: int) -> dict[str, tuple[tuple, jnp.dtype]]:
        if self.format in ("bf16", "f32"):
            dtype = jnp.bfloat16 if self.format == "bf16" else jnp.float32
            return {stem: (self.shape, dtype)}
        *lead, n, k = self.shape
        if self.format == "fp8":
            scale = (*lead, -(-n // block), -(-k // block))
            return {
                f"{stem}.weight": (self.shape, jnp.float8_e4m3fn),
                f"{stem}.scale": (scale, jnp.uint8),
            }
        if self.format in ("fp4", "fp8_rows"):
            dtype = jnp.int8 if self.format == "fp4" else jnp.float8_e4m3fn
            packed = k // 2 if self.format == "fp4" else k
            return {
                f"{stem}.weight": ((*lead, n, packed), dtype),
                f"{stem}.scale": ((*lead, n, k // block), jnp.uint8),
            }
        raise ValueError(f"unknown weight format {self.format!r}")


def _matrix(format: str, shape: tuple[int, ...], gain: float) -> Family:
    """``gain / sqrt(K)``: the released checkpoint's magnitude at full width,
    and the same activation scale at reduced widths."""
    return Family(format, shape, gain / math.sqrt(shape[-1]))


def families(cfg: Config) -> dict[str, Family]:
    """Every backbone tensor (DSpark ``mtp.*`` excluded), keyed by stem."""
    h, hd, qr = cfg.hidden, cfg.head_dim, cfg.q_rank
    inter, mix, experts = cfg.expert_hidden, cfg.mix, cfg.experts
    out: dict[str, Family] = {
        "embed.weight": Family("bf16", (cfg.vocab, h), 0.12),
        "head.weight": _matrix("bf16", (cfg.vocab, h), 11.4),
        "norm.weight": Family("bf16", (h,), 0.02, 0.27),
    }
    for spec in cfg.layer_specs:
        p = f"layers.{spec.layer}."
        layer = {
            "attn_norm.weight": Family("bf16", (h,), 0.002, 0.025),
            "ffn_norm.weight": Family("bf16", (h,), 0.02, 0.2),
            "attn.wq_a": _matrix("fp8", (qr, h), 1.4),
            "attn.q_norm.weight": Family("bf16", (qr,), 0.1, 0.95),
            "attn.wq_b": _matrix("fp8", (cfg.heads * hd, qr), 0.9),
            "attn.wkv": _matrix("fp8", (hd, h), 1.7),
            "attn.kv_norm.weight": Family("bf16", (hd,), 0.04, 0.4),
            "attn.wo_a": _matrix(
                "fp8", (cfg.o_groups * cfg.o_rank, cfg.heads_per_group * hd), 1.5
            ),
            "attn.wo_b": _matrix("fp8", (h, cfg.o_groups * cfg.o_rank), 1.8),
            "attn.attn_sink": Family("f32", (cfg.heads,), 0.2, 0.1),
            "ffn.gate.weight": _matrix("bf16", (experts, h), 2.9),
            "ffn.gate.bias": Family("f32", (experts,), 0.04, 10.0),
            "ffn.gate.bias_vl": Family("f32", (experts,), 0.04, 10.0),
            "ffn.experts.w1": _matrix("fp4", (experts, inter, h), 1.6),
            "ffn.experts.w3": _matrix("fp4", (experts, inter, h), 1.6),
            "ffn.experts.w2": _matrix("fp4", (experts, h, inter), 1.1),
            "ffn.shared_experts.w1": _matrix("fp8", (inter, h), 1.4),
            "ffn.shared_experts.w3": _matrix("fp8", (inter, h), 1.4),
            "ffn.shared_experts.w2": _matrix("fp8", (h, inter), 1.0),
        }
        for sub in ("attn", "ffn"):
            layer[f"hc_{sub}_fn"] = _matrix("f32", (mix, cfg.hc * h), 5.7)
            layer[f"hc_{sub}_base"] = Family("f32", (mix,), 0.0)
            layer[f"hc_{sub}_scale"] = Family("f32", (3,), 0.0)
        if spec.owns_compressor:
            layer["attn.compressor.wkv.weight"] = _matrix("bf16", (hd, h), 1.8)
            if spec.compress_ratio > 1:
                layer["attn.compressor.wgate.weight"] = _matrix("bf16", (hd, h), 1.8)
            layer["attn.compressor.norm.weight"] = Family("bf16", (hd,), 0.06, 0.5)
            layer["attn.indexer.wk.weight"] = _matrix(
                "bf16", (cfg.index_head_dim, hd), 0.45
            )
            layer["attn.indexer.k_norm.weight"] = Family(
                "bf16", (cfg.index_head_dim,), 0.15, 0.5
            )
        if spec.runs_indexer:
            layer["attn.indexer.wq_b"] = _matrix(
                "fp8", (cfg.index_heads * cfg.index_head_dim, qr), 1.8
            )
            layer["attn.indexer.weights_proj.weight"] = _matrix(
                "bf16", (cfg.index_heads, h), 3.6
            )
        if spec.engram:
            rows = cfg.engram_num_embeddings[cfg.engram_layers.index(spec.layer)]
            layer["engram.embed"] = Family("fp8_rows", (rows, cfg.engram_head_dim), 0.9)
            layer["engram.wkv"] = _matrix(
                "fp8",
                ((cfg.hc + 1) * h, cfg.engram_columns * cfg.engram_head_dim),
                0.8,
            )
            layer["engram.q_weight"] = Family("bf16", (cfg.hc, h), 0.1, 0.014)
            layer["engram.k_weight"] = Family("bf16", (cfg.hc, h), 0.1, 0.014)
        out.update({p + name: family for name, family in layer.items()})
    return out


def tensor_shapes(cfg: Config) -> dict[str, tuple[tuple, jnp.dtype]]:
    shapes = {}
    for stem, family in families(cfg).items():
        shapes.update(family.tensors(stem, cfg.block))
    return shapes


_SAFETENSORS_DTYPES = {
    "F8_E4M3": jnp.float8_e4m3fn,
    "F8_E8M0": np.uint8,
    "I8": np.int8,
    "BF16": jnp.bfloat16,
    "F32": np.float32,
}


def _header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return 8 + size, json.loads(f.read(size))


def read_checkpoint(directory: str | Path, cfg: Config, include=None) -> dict:
    """Checkpoint-format tensors of the stems ``include(stem)`` accepts.

    Reads the shard headers and memory-maps the tensors (NumPy arrays; routed
    experts are stacked, a copy).
    """
    directory = Path(directory)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    shards = index["weight_map"]
    headers: dict[str, tuple[int, dict]] = {}

    def tensor(name: str) -> np.ndarray:
        shard = shards[name]
        if shard not in headers:
            headers[shard] = _header(directory / shard)
        offset, entries = headers[shard]
        entry = entries[name]
        start, end = entry["data_offsets"]
        data = np.memmap(
            directory / shard, np.uint8, "r", offset + start, (end - start,)
        )
        return data.view(_SAFETENSORS_DTYPES[entry["dtype"]]).reshape(entry["shape"])

    out = {}
    for stem, family in families(cfg).items():
        if include is not None and not include(stem):
            continue
        for name in family.tensors(stem, cfg.block):
            if ".ffn.experts." in name:
                layer, tail = name.split(".ffn.experts.")
                out[name] = np.stack(
                    [
                        tensor(f"{layer}.ffn.experts.{e}.{tail}")
                        for e in range(cfg.experts)
                    ]
                )
            else:
                out[name] = tensor(name)
    return out


def _truncate_bf16(values: jax.Array) -> jax.Array:
    bits = jax.lax.bitcast_convert_type(values, jnp.uint32) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def pack_mix(fn: jax.Array) -> jax.Array:
    """FP32 mixer ``[mix, K]`` as BF16 ``[K, 128]`` columns ``hi | mid | lo | 0``.

    ``hi + mid + lo == fn`` exactly (hi and mid by truncation).
    """
    high = _truncate_bf16(fn)
    middle = _truncate_bf16(fn - high)
    low = fn - high - middle
    parts = jnp.concatenate((high, middle, low)).astype(jnp.bfloat16)
    return jnp.pad(parts.T, ((0, 0), (0, 128 - parts.shape[0])))


def _channels(checkpoint: dict, *stems: str) -> tuple[jax.Array, jax.Array]:
    """Checkpoint FP8 linears (rows concatenated) as stock ``[K, N]`` + ``[N]``."""
    rows = jnp.concatenate(
        [
            dequant_fp8(checkpoint[f"{s}.weight"], checkpoint[f"{s}.scale"])
            for s in stems
        ]
    )
    weight, scale = quantize_channels(rows)
    return weight.T, scale


def _stock_experts(cfg: Config, checkpoint: dict, prefix: str) -> dict:
    """MXFP4 experts as the fused EP kernel holds them: K-major Four-Over-Six FP4.

    ``w13`` ``[E, hidden, 2 * padded]`` has the gate in columns ``[0, I)`` and
    the up projection in ``[padded, padded + I)``, zeros elsewhere; ``w2``
    ``[E, padded, hidden]`` has zero rows from ``I``.
    """
    pad = cfg.expert_padded - cfg.expert_hidden

    def convert(weights):
        w1, s1, w3, s3, w2, s2 = weights
        halves = [
            jnp.pad(dequant_fp4(w, s).T.astype(jnp.float32), ((0, 0), (0, pad)))
            for w, s in ((w1, s1), (w3, s3))
        ]
        w13, w13_scale = quantize_fp4_blocks(jnp.concatenate(halves, -1), cfg.fp4_block)
        down = jnp.pad(dequant_fp4(w2, s2).T.astype(jnp.float32), ((0, pad), (0, 0)))
        w2q, w2_scale = quantize_fp4_blocks(down, cfg.w2_block)
        return w13, w13_scale, w2q, w2_scale

    stems = [
        f"{prefix}experts.{n}.{k}"
        for n in ("w1", "w3", "w2")
        for k in ("weight", "scale")
    ]
    w13, w13_scale, w2, w2_scale = jax.lax.map(
        convert, tuple(checkpoint[s] for s in stems)
    )
    return {
        f"{prefix}experts.w13.weight": w13,
        f"{prefix}experts.w13.weight_scale": w13_scale,
        f"{prefix}experts.w2.weight": w2,
        f"{prefix}experts.w2.weight_scale": w2_scale,
    }


def stock_weights(cfg: Config, checkpoint: dict[str, jax.Array]) -> dict:
    """Checkpoint-format weights converted as the stock TPU loader converts them.

    Dense FP8 linears become per-output-channel E4M3 ``[K, N]`` with FP32
    ``weight_scale`` ``[N]`` (``attn.fused_wqa_wkv`` is ``wq_a`` and ``wkv``
    stacked; ``ffn.shared_experts.gate_up`` is ``w1`` and ``w3``); routed
    experts become ``ffn.experts.w13`` and ``.w2`` (``_stock_experts``); the
    FP32 mixers are packed (``pack_mix``), layer 0's attention mixer also
    summed over the copies (``hc_attn_fn_broadcast``). Every other tensor
    stays as stored.
    """
    out = dict(checkpoint)
    dense = {
        "attn.fused_wqa_wkv": ("attn.wq_a", "attn.wkv"),
        "attn.wq_b": ("attn.wq_b",),
        "attn.wo_a": ("attn.wo_a",),
        "attn.wo_b": ("attn.wo_b",),
        "attn.indexer.wq_b": ("attn.indexer.wq_b",),
        "ffn.shared_experts.gate_up": (
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w3",
        ),
        "ffn.shared_experts.down": ("ffn.shared_experts.w2",),
        "engram.wkv": ("engram.wkv",),
    }
    for spec in cfg.layer_specs:
        p = f"layers.{spec.layer}."
        for name, stems in dense.items():
            if f"{p}{stems[0]}.weight" not in checkpoint:
                continue
            weight, scale = _channels(checkpoint, *(p + s for s in stems))
            for stem in stems:
                out.pop(f"{p}{stem}.weight")
                out.pop(f"{p}{stem}.scale")
            out[f"{p}{name}.weight"], out[f"{p}{name}.weight_scale"] = weight, scale
        if f"{p}ffn.experts.w1.weight" in checkpoint:
            for n in ("w1", "w3", "w2"):
                for kind in ("weight", "scale"):
                    out.pop(f"{p}ffn.experts.{n}.{kind}")
            out.update(_stock_experts(cfg, checkpoint, p + "ffn."))
        for sub in ("attn", "ffn"):
            out[f"{p}hc_{sub}_fn"] = pack_mix(checkpoint[f"{p}hc_{sub}_fn"])
    fn = checkpoint["layers.0.hc_attn_fn"]
    out["layers.0.hc_attn_fn_broadcast"] = fn.reshape(cfg.mix, cfg.hc, -1).sum(1)
    return out


def sharded(name: str) -> bool:
    """Whether ``stock_shardings`` splits ``name`` over the mesh (axis 0)."""
    return ".ffn.experts." in name or ".engram.embed." in name


def stock_shardings(mesh: Mesh, names) -> dict[str, NamedSharding]:
    """Routed experts by expert and Engram tables by row over the mesh's axis;
    everything else replicated."""
    (axis,) = mesh.axis_names
    split, whole = NamedSharding(mesh, P(axis)), NamedSharding(mesh, P())
    return {name: split if sharded(name) else whole for name in names}


def engram_rank_columns(cfg: Config, rank: int) -> tuple[int, ...]:
    """Hash columns whose buckets rank ``rank`` holds (its heads, every n-gram)."""
    per_rank = cfg.layout.engram_heads
    heads = range(rank * per_rank, (rank + 1) * per_rank)
    return tuple(
        n * cfg.engram_heads + h for n in range(cfg.engram_ngram - 1) for h in heads
    )


def engram_rank_rows(
    cfg: Config, engram: int, rank: int
) -> tuple[tuple[int, int], ...]:
    """``(start, rows)`` of each held column in Engram layer ``engram``'s table."""
    layout = cfg.engram
    return tuple(
        (layout.offsets[engram][c], layout.primes[engram][c])
        for c in engram_rank_columns(cfg, rank)
    )


def etp_w2_blocks(cfg: Config, rank: int) -> tuple[int, int]:
    """``(first, count)`` of the ``w2`` scale blocks rank ``rank``'s rows span."""
    columns = cfg.layout.expert_columns
    first = rank * columns // cfg.w2_block
    last = ((rank + 1) * columns - 1) // cfg.w2_block
    return first, last - first + 1


def _halves(value: jax.Array, axis: int, width: int, rank: int) -> jax.Array:
    """Rank ``rank``'s slice of both halves (gate | up) of a ``2 * half`` axis."""
    half = value.shape[axis] // 2
    return jnp.concatenate(
        [
            jax.lax.slice_in_dim(
                value, h + rank * width, h + (rank + 1) * width, axis=axis
            )
            for h in (0, half)
        ],
        axis=axis,
    )


def shard(
    weights: dict[str, jax.Array], cfg: Config, rank: int, experts: str = "ep"
) -> dict:
    """Rank ``rank``'s slices of the stock-format weights under the TP8 layout.

    Attention is TP by output group (``wq_b`` columns of the rank's heads,
    ``wo_a`` columns of its group, ``wo_b`` rows, the sinks), the shared
    expert TP on its intermediate (gate and up columns, ``down`` rows) and the
    LM head by vocabulary. Routed experts are either ``"ep"`` (whole experts)
    or ``"etp"`` (``layout.expert_columns`` of the padded intermediate: gate
    and up columns of ``w13``, rows of ``w2`` with the scale blocks
    ``etp_w2_blocks`` names). An Engram table keeps the rows of the rank's
    hash columns (``engram_rank_rows``), concatenated. The rest is replicated.
    """
    if experts not in ("ep", "etp"):
        raise ValueError(f"routed experts shard as 'ep' or 'etp', not {experts!r}")
    layout = cfg.layout
    heads = layout.heads * cfg.head_dim
    plain = {
        "attn.wq_b.weight": (1, heads),
        "attn.wq_b.weight_scale": (0, heads),
        "attn.wo_a.weight": (1, cfg.o_rank),
        "attn.wo_a.weight_scale": (0, cfg.o_rank),
        "attn.wo_b.weight": (0, cfg.o_rank),
        "attn.attn_sink": (0, layout.heads),
        "ffn.shared_experts.down.weight": (0, layout.shared_columns),
    }
    if experts == "ep":
        for name in ("w13.weight", "w13.weight_scale", "w2.weight", "w2.weight_scale"):
            plain[f"ffn.experts.{name}"] = (0, layout.experts)
    else:
        plain["ffn.experts.w2.weight"] = (1, layout.expert_columns)
    out = {}
    for name, value in weights.items():
        local = name.split(".", 2)[2] if name.startswith("layers.") else name
        if ".engram.embed." in name:
            layer = int(name.split(".")[1])
            spans = engram_rank_rows(cfg, cfg.engram_layers.index(layer), rank)
            out[name] = jnp.concatenate([value[s : s + n] for s, n in spans])
        elif local in plain:
            axis, size = plain[local]
            out[name] = jax.lax.slice_in_dim(
                value, rank * size, (rank + 1) * size, axis=axis
            )
        elif local.startswith("ffn.shared_experts.gate_up."):
            out[name] = _halves(value, value.ndim - 1, layout.shared_columns, rank)
        elif experts == "etp" and local.startswith("ffn.experts.w13."):
            out[name] = _halves(value, value.ndim - 1, layout.expert_columns, rank)
        elif experts == "etp" and local == "ffn.experts.w2.weight_scale":
            first, count = etp_w2_blocks(cfg, rank)
            out[name] = value[:, first : first + count]
        elif name == "head.weight":
            rows = layout.vocab_rows
            out[name] = value[rank * rows : (rank + 1) * rows]
        else:
            out[name] = value
    return out
