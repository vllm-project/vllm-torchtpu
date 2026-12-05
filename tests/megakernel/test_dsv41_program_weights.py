# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stack's compressor / indexer families and attention parameters built
from stock-shaped arrays (``program_weights.build``)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import program_weights as pw
from vllm_torchtpu.megakernel.deepseek_v41.kernels import compressor, stack

pytestmark = pytest.mark.cpu_test

SHARDS = (0, 1, 6, 7, 2, 3, 4, 5)
BF16 = jnp.dtype(jnp.bfloat16)


def _spec(layers):
    return stack.StackSpec(
        rows=1,
        layers=layers,
        engram_tables="host",
        engram_host_rows=(16, 16),
        experts_layout="ep",
        expert_words="u8",
        expert_scales="blocked",
        shard_of_rank=SHARDS,
    )


def _layer(i, rng):
    width = 512 if i == stack.CANDIDATE_SOURCE else 1024
    out = {
        "attn.q_norm.weight": rng.standard_normal(1280).astype(np.float32),
        "attn.kv_norm.weight": rng.standard_normal(512).astype(np.float32),
        pw.SINKS: rng.standard_normal(8).astype(np.float32),
    }
    if i in stack.COMPRESSOR_SOURCES:
        out |= {
            "attn.compressor.fused_wkv_wgate.weight": rng.standard_normal(
                (width, 5120)
            ).astype(BF16),
            "attn.compressor.norm.weight": rng.standard_normal(512).astype(BF16),
            "attn.indexer.k_norm.weight": rng.standard_normal(128).astype(BF16),
            "attn.indexer.wk.weight": rng.standard_normal((128, 512)).astype(BF16),
        }
    if i in stack.INDEXER_LAYERS:
        out |= {
            "attn.indexer.wq_b.weight": rng.standard_normal((1280, 4096)).astype(
                jnp.float8_e4m3fn
            ),
            "attn.indexer.wq_b.weight_scale": rng.uniform(0.5, 1, 4096).astype(
                np.float32
            ),
            "attn.indexer.weights_proj.weight": rng.standard_normal((32, 5120)).astype(
                BF16
            ),
        }
    return out


def test_index_families_and_attention_params():
    rng = np.random.default_rng(0)
    spec = _spec(21)
    layers = [_layer(i, rng) for i in range(spec.layers)]
    sinks = [rng.standard_normal(64).astype(np.float32) for _ in layers]
    names = [n for n in spec.weight_shapes() if n.startswith(("comp_", "idx_"))]
    out = pw.build(spec, layers, {}, shard=6, sinks=sinks, only=[*names, "attn_params"])
    shapes = spec.weight_shapes()
    for name in [*names, "attn_params"]:
        assert out[name].shape == shapes[name][0], name
    for k, source in enumerate(stack.RATIO2_SOURCES):
        weight = layers[source]["attn.compressor.fused_wkv_wgate.weight"]
        np.testing.assert_array_equal(out["comp_w2"][k], weight.T)
        np.testing.assert_array_equal(
            out["comp_wk2"][k], layers[source]["attn.indexer.wk.weight"].T
        )
        np.testing.assert_array_equal(
            out["comp_norms2"][k],
            compressor.pack_norms(
                layers[source]["attn.compressor.norm.weight"],
                layers[source]["attn.indexer.k_norm.weight"],
            ),
        )
    l20 = layers[stack.CANDIDATE_SOURCE]["attn.compressor.fused_wkv_wgate.weight"]
    np.testing.assert_array_equal(out["comp_w1"][0], l20.T)
    for k, layer in enumerate(stack.INDEXER_LAYERS):
        if layer < spec.layers:
            np.testing.assert_array_equal(
                out["idx_w"][k], layers[layer]["attn.indexer.wq_b.weight"]
            )
            proj = layers[layer]["attn.indexer.weights_proj.weight"]
            np.testing.assert_array_equal(out["idx_proj"][k][:, :32], proj.T)
            np.testing.assert_array_equal(
                out["idx_s"][k].reshape(-1),
                layers[layer]["attn.indexer.wq_b.weight_scale"],
            )
        else:  # past the program's layers
            assert not np.any(out["idx_w"][k].astype(np.float32))
    block = out["attn_params"][3]
    np.testing.assert_array_equal(block[16:24, 5], layers[3][pw.SINKS])
    for g, shard in enumerate(SHARDS):
        np.testing.assert_array_equal(
            block[24 + 8 * g : 32 + 8 * g, 0], sinks[3][8 * shard : 8 * shard + 8]
        )
