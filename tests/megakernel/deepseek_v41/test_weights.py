# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint formats, the stock conversion against the stock loader, shards."""

import json
import struct

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.deepseek_v41.kernels import numerics, weights
from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Config

from . import dummy_checkpoint, oracle

pytestmark = pytest.mark.cpu_test

# Shard headers of the released checkpoint.
CHECKPOINT = {
    "layers.0.attn.wq_a.weight": ((1280, 5120), jnp.float8_e4m3fn),
    "layers.0.attn.wq_a.scale": ((40, 160), jnp.uint8),
    "layers.0.attn.wq_b.scale": ((1024, 40), jnp.uint8),
    "layers.0.attn.wkv.weight": ((512, 5120), jnp.float8_e4m3fn),
    "layers.0.attn.wo_a.weight": ((8192, 4096), jnp.float8_e4m3fn),
    "layers.0.attn.wo_a.scale": ((256, 128), jnp.uint8),
    "layers.0.attn.wo_b.scale": ((160, 256), jnp.uint8),
    "layers.0.attn.attn_sink": ((64,), jnp.float32),
    "layers.0.hc_attn_fn": ((24, 20480), jnp.float32),
    "layers.0.ffn.gate.weight": ((384, 5120), jnp.bfloat16),
    "layers.0.ffn.shared_experts.w2.scale": ((160, 72), jnp.uint8),
    "layers.0.ffn.experts.w1.weight": ((384, 2304, 2560), jnp.int8),
    "layers.0.ffn.experts.w1.scale": ((384, 2304, 160), jnp.uint8),
    "layers.0.ffn.experts.w2.weight": ((384, 5120, 1152), jnp.int8),
    "layers.0.ffn.experts.w2.scale": ((384, 5120, 72), jnp.uint8),
    "layers.1.engram.embed.weight": ((384006168, 256), jnp.float8_e4m3fn),
    "layers.1.engram.embed.scale": ((384006168, 8), jnp.uint8),
    "layers.1.engram.wkv.scale": ((800, 192), jnp.uint8),
    "layers.1.engram.q_weight": ((4, 5120), jnp.bfloat16),
    "layers.2.attn.compressor.wgate.weight": ((512, 5120), jnp.bfloat16),
    "layers.2.attn.indexer.wq_b.scale": ((128, 40), jnp.uint8),
    "layers.2.attn.indexer.wk.weight": ((128, 512), jnp.bfloat16),
    "layers.20.attn.compressor.wkv.weight": ((512, 5120), jnp.bfloat16),
    "layers.24.attn.indexer.weights_proj.weight": ((32, 5120), jnp.bfloat16),
    "head.weight": ((129280, 5120), jnp.bfloat16),
}
ABSENT = (
    "layers.0.engram.wkv.weight",
    "layers.3.attn.compressor.wkv.weight",
    "layers.3.attn.indexer.wq_b.weight",
    "layers.20.attn.compressor.wgate.weight",
    "layers.24.attn.indexer.wk.weight",
)


def test_checkpoint_names_and_shapes():
    shapes = weights.tensor_shapes(Config())
    for name, expected in CHECKPOINT.items():
        assert shapes[name] == expected, name
    assert not set(ABSENT) & set(shapes)


def test_dummy_magnitudes_match_the_release():
    """Block exponents near the checkpoint's (-12 for wq_a), dequant std 0.02."""
    cfg = Config()
    family = weights.families(cfg)["layers.0.attn.wq_a"]
    tensors = dummy_checkpoint.dummy_family(cfg, "layers.0.attn.wq_a", family)
    exponents = tensors["layers.0.attn.wq_a.scale"].astype(jnp.int32) - 127
    assert int(jnp.median(exponents)) == -12
    values = numerics.dequant_fp8(*tensors.values())
    assert float(jnp.std(values)) == pytest.approx(0.02, rel=0.05)


def _torch(array):
    return torch.from_numpy(np.asarray(array.astype(jnp.float32)))


def test_channels_match_the_stock_loader(cfg, checkpoint):
    from vllm_torchtpu.layers.core.quantization import quantize_tensor

    stem = "layers.2.attn.wq_b"
    dequant = numerics.dequant_fp8(
        checkpoint[f"{stem}.weight"], checkpoint[f"{stem}.scale"]
    )
    expected, expected_scale = quantize_tensor(_torch(dequant), torch.float8_e4m3fn)
    weight, scale = weights._channels(checkpoint, stem)
    assert np.array_equal(
        np.asarray(weight.T.astype(jnp.float32)), expected.float().numpy()
    )
    assert np.array_equal(np.asarray(scale), expected_scale.numpy().reshape(-1))


def test_mxfp4_dequant_matches_the_stock_loader(checkpoint):
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed

    packed = checkpoint["layers.0.ffn.experts.w2.weight"][:2]
    scale = checkpoint["layers.0.ffn.experts.w2.scale"][:2]
    expected = dequantize_mxfp4_packed(
        torch.from_numpy(np.asarray(packed)),
        torch.from_numpy(np.asarray(scale)),
        axis=2,
        out_dtype=torch.float32,
    )
    got = numerics.dequant_fp4(packed, scale).astype(jnp.float32)
    assert np.array_equal(np.asarray(got), expected.numpy())
    reference = oracle.fp4_dequant(
        torch.from_numpy(np.asarray(packed)), torch.from_numpy(np.asarray(scale))
    )
    assert np.array_equal(np.asarray(got), reference.numpy())


def test_four_over_six_matches_the_stock_requant(cfg, checkpoint):
    from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor

    w = numerics.dequant_fp4(
        checkpoint["layers.0.ffn.experts.w1.weight"][:3],
        checkpoint["layers.0.ffn.experts.w1.scale"][:3],
    )
    w = jnp.swapaxes(w, -1, -2).astype(jnp.float32)
    stock = jax.jit(
        lambda v: quantize_to_native_fp4_kmajor(v, cfg.fp4_block, pack=False)
    )(w)
    ours = numerics.quantize_fp4_blocks(w, cfg.fp4_block)
    for a, b in zip(ours, stock):
        assert np.array_equal(
            np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        )


def test_stock_expert_layout(cfg, checkpoint, stock):
    p = "layers.3.ffn.experts."
    inter, padded = cfg.expert_hidden, cfg.expert_padded
    w13 = stock[p + "w13.weight"].astype(jnp.float32)
    w2 = stock[p + "w2.weight"].astype(jnp.float32)
    assert w13.shape == (cfg.experts, cfg.hidden, 2 * padded)
    assert w2.shape == (cfg.experts, padded, cfg.hidden)
    assert stock[p + "w13.weight_scale"].shape == (
        cfg.experts,
        cfg.hidden // cfg.fp4_block,
        1,
        2 * padded,
    )
    assert not jnp.any(w13[..., inter:padded]) and not jnp.any(
        w13[..., padded + inter :]
    )
    assert not jnp.any(w2[:, inter:])
    gate = numerics.dequant_fp4(checkpoint[p + "w1.weight"], checkpoint[p + "w1.scale"])
    gate = jnp.swapaxes(gate, -1, -2).astype(jnp.float32)
    scale = jnp.repeat(stock[p + "w13.weight_scale"][:, :, 0], cfg.fp4_block, axis=1)
    error = w13[..., :inter] * scale[..., :inter] - gate
    assert float(jnp.sqrt(jnp.mean(error**2) / jnp.mean(gate**2))) < 0.2


def test_pack_mix_is_exact(checkpoint):
    fn = checkpoint["layers.5.hc_ffn_fn"]
    packed = weights.pack_mix(fn).astype(jnp.float32)
    parts = packed[:, :72].T.reshape(3, 24, -1)
    assert np.array_equal(np.asarray(parts[0] + parts[1] + parts[2]), np.asarray(fn))
    assert not jnp.any(packed[:, 72:])


def _f32(array):
    return np.asarray(array.astype(jnp.float32))


def _assemble(shards, axis):
    return _f32(jnp.concatenate(shards, axis=axis))


def test_shards_reassemble(cfg, stock):
    ranks, p = cfg.layout.ranks, "layers.4."
    for experts in ("ep", "etp"):
        parts = [weights.shard(stock, cfg, r, experts) for r in range(ranks)]
        for name, axis in (
            ("attn.wq_b.weight", 1),
            ("attn.wo_a.weight", 1),
            ("attn.wo_b.weight", 0),
            ("attn.attn_sink", 0),
            ("ffn.shared_experts.down.weight", 0),
        ):
            got = _assemble([s[p + name] for s in parts], axis)
            assert np.array_equal(got, _f32(stock[p + name])), name
        head = _assemble([s["head.weight"] for s in parts], 0)
        assert np.array_equal(head, _f32(stock["head.weight"]))
        half = cfg.layout.shared_columns
        gate = _assemble(
            [s[p + "ffn.shared_experts.gate_up.weight"][:, :half] for s in parts], 1
        )
        full = stock[p + "ffn.shared_experts.gate_up.weight"]
        assert np.array_equal(gate, _f32(full[:, : cfg.expert_hidden]))
        w13 = _f32(stock[p + "ffn.experts.w13.weight"])
        if experts == "ep":
            got = _assemble([s[p + "ffn.experts.w13.weight"] for s in parts], 0)
            assert np.array_equal(got, w13)
            continue
        cols = cfg.layout.expert_columns
        got = _assemble([s[p + "ffn.experts.w13.weight"][..., :cols] for s in parts], 2)
        assert np.array_equal(got, w13[..., : cfg.expert_padded])
        for r, s in enumerate(parts):
            first, count = weights.etp_w2_blocks(cfg, r)
            assert s[p + "ffn.experts.w2.weight_scale"].shape[1] == count
            assert first * cfg.w2_block <= r * cols
            assert (r + 1) * cols <= (first + count) * cfg.w2_block


def test_expert_shards_sum_to_the_expert(cfg, stock):
    """ETP ranks' down-projection partials, with the row scales of the whole
    intermediate, sum to the expert's FP32 output."""
    p, e = "layers.6.ffn.experts.", 3
    x = numerics.bf16(jax.random.normal(jax.random.PRNGKey(0), (8, cfg.hidden)) * 0.3)
    q, row_scale = numerics.rowquant_fp8(x)
    w13 = stock[p + "w13.weight"][e].astype(jnp.float32)
    scale13 = jnp.repeat(stock[p + "w13.weight_scale"][e][:, 0], cfg.fp4_block, 0)
    gate_up = (q @ (w13 * scale13)) * row_scale
    inter, padded = cfg.expert_hidden, cfg.expert_padded
    hidden = numerics.swiglu(gate_up[:, :padded], gate_up[:, padded:], cfg.swiglu_limit)
    hidden = jnp.where(jnp.arange(padded) < inter, hidden, 0)
    hq, mid_scale = numerics.rowquant_fp8(numerics.bf16(hidden))
    w2 = stock[p + "w2.weight"][e].astype(jnp.float32)
    w2 = w2 * jnp.repeat(stock[p + "w2.weight_scale"][e][:, 0], cfg.w2_block, 0)
    full = (hq @ w2) * mid_scale
    cols, total = cfg.layout.expert_columns, 0
    for rank in range(cfg.layout.ranks):
        local = weights.shard(
            {k: v for k, v in stock.items() if k.startswith(p)}, cfg, rank, "etp"
        )
        first, _ = weights.etp_w2_blocks(cfg, rank)
        rows = jnp.arange(rank * cols, (rank + 1) * cols)
        block = rows // cfg.w2_block - first
        w2_local = local[p + "w2.weight"][e].astype(jnp.float32)
        w2_local = w2_local * local[p + "w2.weight_scale"][e][block, 0]
        total = total + (hq[:, rows] @ w2_local) * mid_scale
    np.testing.assert_allclose(
        np.asarray(total), np.asarray(full), rtol=1e-5, atol=1e-6
    )


def test_engram_shards_hold_their_heads(cfg, stock):
    name = "layers.14.engram.embed.weight"
    table = stock[name]
    for rank in range(cfg.layout.ranks):
        local = weights.shard({name: table}, cfg, rank)[name]
        spans = weights.engram_rank_rows(cfg, 1, rank)
        assert local.shape[0] == sum(n for _, n in spans)
        start, rows = spans[-1]
        assert np.array_equal(_f32(local[-rows:]), _f32(table[start : start + rows]))


def _write_safetensors(path, tensors):
    names = {
        jnp.float8_e4m3fn: "F8_E4M3",
        jnp.uint8: "F8_E8M0",
        jnp.int8: "I8",
        jnp.bfloat16: "BF16",
        jnp.float32: "F32",
    }
    header, blobs, offset = {}, [], 0
    for name, value in tensors.items():
        blob = np.asarray(value).tobytes()
        header[name] = {
            "dtype": names[value.dtype.type],
            "shape": list(value.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def test_read_checkpoint_stacks_experts(tmp_path, cfg, checkpoint):
    stems = ("layers.2.attn.wq_a", "layers.2.ffn.experts.w2", "layers.2.hc_ffn_fn")
    tensors = {}
    for stem in stems:
        for name, value in checkpoint.items():
            if not name.startswith(stem):
                continue
            if ".experts." in name:
                layer, tail = name.split(".ffn.experts.")
                for e in range(cfg.experts):
                    tensors[f"{layer}.ffn.experts.{e}.{tail}"] = value[e]
            else:
                tensors[name] = value
    _write_safetensors(tmp_path / "shard.safetensors", tensors)
    index = {"weight_map": dict.fromkeys(tensors, "shard.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    loaded = weights.read_checkpoint(tmp_path, cfg, include=lambda s: s in stems)
    assert set(loaded) == {n for n in checkpoint if n.startswith(stems)}
    for name, value in loaded.items():
        assert value.dtype == checkpoint[name].dtype
        assert np.array_equal(
            value.view(np.uint8), np.asarray(checkpoint[name]).view(np.uint8)
        )
