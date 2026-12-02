# Copyright 2026 The SGLang-JAX Authors.
# Modifications Copyright 2026 The vLLM-TorchTPU Authors.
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
"""TPU v7x full-output checks for flash_attention_v2 against FP32 attention."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.flash_attention_v2 import flash_attention


def _reference(
    q,
    k,
    v,
    lengths,
    *,
    causal,
    window_size=(-1, -1),
    logits_soft_cap=0.0,
    attention_sink=None,
):
    outputs = []
    start = 0
    for length in lengths:
        stop = start + length
        qs, ks, vs = (x[start:stop].astype(jnp.float32) for x in (q, k, v))
        repeats = q.shape[1] // k.shape[1]
        ks, vs = (jnp.repeat(x, repeats, axis=1) for x in (ks, vs))
        scores = jnp.einsum("qhd,khd->hqk", qs, ks, precision=jax.lax.Precision.HIGHEST)
        scores *= q.shape[-1] ** -0.5
        if logits_soft_cap:
            scores = logits_soft_cap * jnp.tanh(scores / logits_soft_cap)
        qi, ki = jnp.arange(length)[:, None], jnp.arange(length)[None, :]
        valid = jnp.ones((length, length), dtype=jnp.bool_)
        if causal:
            valid &= ki <= qi
        if window_size[0] >= 0:
            valid &= ki >= qi - window_size[0]
        if window_size[1] >= 0:
            valid &= ki <= qi + window_size[1]
        scores = jnp.where(valid, scores, -jnp.inf)
        if attention_sink is not None:
            sink = jnp.full((*scores.shape[:-1], 1), attention_sink, jnp.float32)
            probabilities = jax.nn.softmax(
                jnp.concatenate((scores, sink), axis=-1), axis=-1
            )[..., :-1]
        else:
            probabilities = jax.nn.softmax(scores, axis=-1)
        outputs.append(
            jnp.einsum(
                "hqk,khd->qhd", probabilities, vs, precision=jax.lax.Precision.HIGHEST
            )
        )
        start = stop
    return jnp.concatenate(outputs)


def _require_tpu_v7x() -> None:
    devices = jax.local_devices()
    if not any(d.platform == "tpu" and d.device_kind == "TPU7x" for d in devices):
        pytest.skip("Flash Attention v2 requires TPU v7x")


@pytest.mark.parametrize(
    "dim,heads,kv_heads,lengths,mode,options",
    [
        # DeepSeek-V4.1 ViT (16 heads, head_dim=64, non-causal, packed multi-image)
        (64, 16, 16, (1521, 1600, 3025), "normal", {"causal": False}),
        # Qwen3-VL ViT (16 heads, head_dim=72, non-causal)
        (72, 16, 16, (63, 257, 1728), "normal", {"causal": False}),
        # Qwen2.5-VL ViT (16 heads, head_dim=80, non-causal)
        (80, 16, 16, (256, 1024), "normal", {"causal": False}),
        # Kimi-K3 ViT (12 heads, head_dim=128, non-causal)
        (128, 12, 12, (512, 1536), "normal", {"causal": False}),
        # Causal + fixed-anchor recovery paths (D256)
        (256, 32, 32, (2048,), "normal", {"causal": True}),
        (256, 32, 32, (2048,), "forced", {"causal": True}),
        (256, 32, 32, (2048,), "mixed", {"causal": True}),
        # GQA + window + soft_cap + sink
        (
            128,
            16,
            4,
            (63, 1985),
            "normal",
            {
                "causal": True,
                "window_size": (127, 63),
                "logits_soft_cap": 30.0,
                "attention_sink": 0.3,
            },
        ),
    ],
)
def test_full_output(dim, heads, kv_heads, lengths, mode, options):
    _require_tpu_v7x()
    keys = jax.random.split(jax.random.key(42), 3)
    tokens = sum(lengths)
    q = jax.random.normal(keys[0], (tokens, heads, dim), jnp.bfloat16)
    k = jax.random.normal(keys[1], (tokens, kv_heads, dim), jnp.bfloat16)
    v = jax.random.normal(keys[2], (tokens, kv_heads, dim), jnp.bfloat16)
    boundaries = np.array([0, *np.cumsum(lengths)], np.int32)
    if dim in (64, 72):
        boundaries = np.pad(boundaries, (0, 10 - len(boundaries)), mode="edge")
    cu = jnp.asarray(boundaries)
    force = jnp.arange(heads) % 2 if mode == "mixed" else mode == "forced"
    actual = jax.jit(
        lambda q, k, v, cu: flash_attention(
            q, k, v, cu, cu, force_recovery=force, **options
        )
    )(q, k, v, cu)
    expected = _reference(q, k, v, lengths, **options)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(expected, np.float32),
        atol=0.01,
        rtol=0.01,
    )


def test_multi_image_order_invariance_and_padding_isolation():
    """Packed D64 multi-image outputs must match across order and tail pad."""
    _require_tpu_v7x()
    lengths = (1521, 3025, 5476)
    keys = jax.random.split(jax.random.key(7), 3)
    segs = []
    for i, length in enumerate(lengths):
        k0, k1, k2 = jax.random.split(jax.random.fold_in(keys[0], i), 3)
        segs.append(
            tuple(
                jax.random.normal(k, (length, 16, 64), jnp.bfloat16)
                for k in (k0, k1, k2)
            )
        )

    def run_packed(ordered_segs, total_capacity):
        q = jnp.concatenate([s[0] for s in ordered_segs], axis=0)
        k = jnp.concatenate([s[1] for s in ordered_segs], axis=0)
        v = jnp.concatenate([s[2] for s in ordered_segs], axis=0)
        lens = [s[0].shape[0] for s in ordered_segs]
        pad = total_capacity - sum(lens)
        q, k, v = (jnp.pad(x, ((0, pad), (0, 0), (0, 0))) for x in (q, k, v))
        cu = jnp.asarray([0, *np.cumsum(lens), sum(lens), sum(lens)], jnp.int32)
        out = jax.jit(
            lambda q, k, v, cu: flash_attention(q, k, v, cu, cu, causal=False)
        )(q, k, v, cu)
        pieces = []
        off = 0
        for length in lens:
            pieces.append(np.asarray(out[off : off + length], np.float32))
            off += length
        return pieces

    fwd = run_packed(segs, total_capacity=12288)
    rev = list(reversed(run_packed(list(reversed(segs)), total_capacity=16384)))
    for a, b in zip(fwd, rev, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["cpu", "TPU v6e", "TPU7x"])
def test_device_target(kind):
    device = AbstractDevice(
        kind, num_cores=1, platform="cpu" if kind == "cpu" else "tpu"
    )
    qkv = jax.ShapeDtypeStruct((0, 16, 64), jnp.bfloat16)
    cu = jax.ShapeDtypeStruct((2,), jnp.int32)
    with use_abstract_mesh(AbstractMesh((), (), abstract_device=device)):
        if kind == "TPU7x":
            assert (
                jax.eval_shape(flash_attention, qkv, qkv, qkv, cu, cu).shape
                == qkv.shape
            )
        else:
            with pytest.raises(ValueError, match="requires a TPU v7x target"):
                jax.eval_shape(flash_attention, qkv, qkv, qkv, cu, cu)
