# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual distributed head, including on CPU-only test hosts."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def test_distributed_logits_and_tokens():
    # Changing device count after importing JAX doesn't change its CPU backend.
    subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "JAX_PLATFORMS": "cpu", "JAX_NUM_CPU_DEVICES": "4"},
        check=True,
        timeout=120,
    )


def _check():
    # The numerical kernels are standalone: no serving or accelerator plugins.
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "src/vllm_torchtpu/kernels"
    spec = importlib.util.spec_from_file_location("vp", path / "vocab_parallel_head.py")
    assert spec is not None and spec.loader is not None
    vp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vp)
    world, vocab, width, latent, block = 4, 32, 8, 3, 5
    mesh = Mesh(np.array(jax.devices()), ("d",))

    def put(x):
        return jax.device_put(x, NamedSharding(mesh, P("d")))

    rng = np.random.default_rng(5)

    def matrix(rows, cols):
        return jnp.asarray(rng.standard_normal((rows, cols)), dtype=jnp.bfloat16)

    def dot(x, w):
        return jnp.dot(x, w.T, preferred_element_type=jnp.float32)

    x = matrix(world * block * 2, width)
    w = matrix(vocab, width)
    # Cross-shard ties; invalid padding would win otherwise.
    w = w.at[13].set(w[1]).at[25:].set(100)
    for fp32 in (False, True):
        for valid in (3, 16, 25, vocab):
            logits = dot(x, w[:valid])
            if not fp32:
                logits = logits.astype(jnp.bfloat16)
            for greedy in (False, True):
                head = vp.make_head(
                    mesh, world, vocab, fp32=fp32, greedy=greedy, valid_vocab=valid
                )
                got = jax.jit(head)(put(x), put(w))
                want = logits.argmax(-1) if greedy else logits
                np.testing.assert_array_equal(got, want)
                assert got.dtype == want.dtype

        w1, w2 = matrix(vocab, latent), matrix(vocab, latent)
        anchors = jnp.arange(world * 2, dtype=jnp.int32)
        base = dot(x, w).reshape(-1, block, vocab)
        if not fp32:
            base = base.astype(jnp.bfloat16)
        ids = []
        prev = anchors
        for step in range(block):
            bias = dot(w1[prev], w2)
            if not fp32:
                bias = bias.astype(jnp.bfloat16)
            prev = (base[:, step] + bias).argmax(-1)
            ids.append(prev)
        picks = vp.make_picks(mesh, world, vocab, block, fp32=fp32)
        got = jax.jit(picks)(
            *map(put, (x, w, jnp.tile(w1, (world, 1)), w2, anchors, jnp.arange(world)))
        )
        np.testing.assert_array_equal(got, jnp.stack(ids, axis=1))


if __name__ == "__main__":
    _check()
