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
"""The streaming LM head with its row-block all-to-all (or all-gather) fused
in (`lm_head_logits_all_to_all`) in interpret mode over 8 CPU devices: the
same bits as `lm_head_logits` on every rank then XLA's all-to-all (or
all-gather)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels import lm_head_stream as kernel  # noqa: E402

N = 8
HIDDEN = 256


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    call = pl.pallas_call

    def interpreted(*args, **kwargs):
        return call(*args, **{**kwargs, "interpret": pltpu.InterpretParams()})

    monkeypatch.setattr(kernel.pl, "pallas_call", interpreted)


def _mesh():
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _inputs(rows, vocab, seed=0):
    rng = np.random.default_rng(seed)
    # Every rank's rows and its own vocab shard.
    x = jnp.asarray(rng.standard_normal((N * rows, HIDDEN)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((N * vocab, HIDDEN)) * 0.1, jnp.bfloat16)
    return x, w


def _fused(x, w, **kw):
    ranks = np.arange(N, dtype=np.int32)
    f = jax.shard_map(
        lambda x, w, r: kernel.lm_head_logits_all_to_all(x, w, r, N, **kw),
        mesh=_mesh(),
        in_specs=(P("x"),) * 3,
        out_specs=P("x"),
        check_vma=False,
    )
    return np.asarray(jax.jit(f)(x, w, ranks))


def _unfused(x, w, gather=False):
    def body(x, w):
        shard = kernel.lm_head_logits(x, w)
        if gather:
            return jax.lax.all_gather(shard, "x")
        blocks = shard.reshape(N, -1, shard.shape[-1])
        return jax.lax.all_to_all(blocks, "x", 0, 0, tiled=True)

    f = jax.shard_map(
        body, mesh=_mesh(), in_specs=(P("x"),) * 2, out_specs=P("x"), check_vma=False
    )
    return np.asarray(jax.jit(f)(x, w))


@pytest.mark.parametrize(
    "rows,vocab",
    [
        (8, 512),  # one row a rank, one chunk
        (40, 3 * 512 + 432),  # 5 rows a rank, more chunks than staging, a tail
        (16, 6 * 512),  # more chunks than the weight ring, no tail
    ],
)
def test_fused_equals_head_then_all_to_all(interpret, rows, vocab):
    x, w = _inputs(rows, vocab)
    got, want = _fused(x, w), _unfused(x, w)
    vp = kernel.padded_vocab(vocab)
    assert got.shape == (N * N, rows // N, vp) and want.shape[-1] == vocab
    assert np.array_equal(got[..., :vocab].view(np.int16), want.view(np.int16))
    assert not got[..., vocab:].astype(np.float32).any()


@pytest.mark.parametrize("rows,vocab", [(16, 3 * 512 + 432), (3, 512)])
def test_fused_gather_equals_head_then_all_gather(interpret, rows, vocab):
    x, w = _inputs(rows, vocab)
    got, want = _fused(x, w, gather=True), _unfused(x, w, gather=True)
    vp = kernel.padded_vocab(vocab)
    assert got.shape == (N * N, rows, vp) and want.shape == (N * N, rows, vocab)
    assert np.array_equal(got[..., :vocab].view(np.int16), want.view(np.int16))
    assert not got[..., vocab:].astype(np.float32).any()


def test_rows_must_split(interpret):
    x, w = _inputs(12, 512)
    with pytest.raises(ValueError, match="do not split"):
        _fused(x, w)
