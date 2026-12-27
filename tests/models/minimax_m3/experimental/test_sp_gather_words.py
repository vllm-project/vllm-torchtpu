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
"""SP e4m3 rows gathered as int32 words (sp_gather_words), on
CPU: the words `sp_norm.add_norm_quant` writes, their rows back in XLA
(`ragged_gather_v2.words_to_rows`), and the shared expert's fused gate_up +
SwiGLU-OAI on words or e4m3 rows (`shared_gate_up`, interpret mode) against
the unfused chain."""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import (
    byte_transpose,
    words_to_rows,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import shared_gate_up, sp_norm

EPS = 1e-6
LIMIT, ALPHA, BETA = 7.0, 1.702, 1.0


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _words(q):
    """Columns c + j * H / 4 of a row in its word c, byte j (low first)."""
    b = np.asarray(jax.lax.bitcast_convert_type(q, jnp.uint8)).astype(np.uint32)
    b = b.reshape(b.shape[0], 4, -1)
    return (b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16 | b[:, 3] << 24).view(np.int32)


def _e4m3(rng, shape, s=50.0):
    return jnp.asarray(rng.standard_normal(shape) * s, jnp.float8_e4m3fn)


def test_add_norm_quant_words():
    rng = np.random.default_rng(0)
    rows, hidden = 256, 512
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    res, q, scale = sp_norm.add_norm_quant(
        shard, update, weight, eps=EPS, interpret=True
    )
    out = sp_norm.add_norm_quant(
        shard, update, weight, eps=EPS, interpret=True, words=True
    )
    assert len(out) == 4 and out[3].shape == (rows, hidden // 4)
    for a, b in zip(out[:3], (res, q, scale)):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.asarray(out[3]), _words(q))


def test_words_to_rows_round_trip():
    q = _e4m3(np.random.default_rng(1), (64, 256))
    back = words_to_rows(jnp.asarray(_words(q)), jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(back, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(q, jnp.uint8)),
    )


def test_byte_transpose():
    """The SparseCore gather's repack: byte k of output word j is byte j of
    input word k (four gathered rows' words -> four rows per word)."""
    rng = np.random.default_rng(3)
    words = rng.integers(0, 2**32, (4, 64), dtype=np.uint64).astype(np.uint32)
    out = byte_transpose(*jnp.asarray(words.view(np.int32)))
    got = np.stack([np.asarray(o).view(np.uint32) for o in out])
    b = words.view(np.uint8).reshape(4, 64, 4)  # [input k, column, byte j]
    want = b.transpose(2, 1, 0).copy().view(np.uint32)[..., 0]  # [j, column]
    np.testing.assert_array_equal(got, want)


def _act_ref(q, rs, w, ws):
    """quant._e4m3_rows_matmul then SiluAndMulWithClamp in f32 on its bf16."""
    acc = jax.lax.dot(q, w, preferred_element_type=jnp.float32)
    gu = (acc * rs * ws).astype(jnp.bfloat16).astype(jnp.float32)
    half = gu.shape[1] // 2
    g = jnp.minimum(gu[:, :half], LIMIT)
    u = jnp.clip(gu[:, half:], -LIMIT, LIMIT)
    return np.asarray(g * jax.nn.sigmoid(ALPHA * g) * (u + BETA), np.float32)


@pytest.mark.parametrize("as_words", [False, True])
def test_gate_up_act_matches_unfused(as_words, monkeypatch):
    # Interpret mode for the CPU run of the TPU kernel.
    real = shared_gate_up.pl.pallas_call
    monkeypatch.setattr(
        shared_gate_up.pl, "pallas_call", lambda *a, **k: real(*a, interpret=True, **k)
    )
    rng = np.random.default_rng(2)
    rows, k, n = 1024, 256, 256
    q = _e4m3(rng, (rows, k))
    rs = jnp.asarray(rng.uniform(1e-3, 1e-2, (rows, 1)), jnp.float32)
    w = _e4m3(rng, (k, n), 1.0)
    ws = jnp.asarray(rng.uniform(1e-3, 1e-2, n), jnp.float32)
    x = jnp.asarray(_words(q)) if as_words else q
    out = shared_gate_up.gate_up_act(x, rs, w, ws, limit=LIMIT, alpha=ALPHA, beta=BETA)
    assert out.shape == (rows, n // 2) and out.dtype == jnp.bfloat16
    ref = _act_ref(q, rs, w, ws)
    np.testing.assert_allclose(np.asarray(out, np.float32), ref, rtol=1e-2, atol=1e-2)


def test_gate_up_act_result_in_hbm():
    # The result is placed in HBM (its reader, the combine, runs after the
    # routed gmm calls), not left for XLA to put in VMEM and evict.
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    rows, k, n = 1024, 256, 256
    args = (
        jax.ShapeDtypeStruct((rows, k // 4), jnp.int32),
        jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((n,), jnp.float32),
    )
    f = functools.partial(
        shared_gate_up.gate_up_act, limit=LIMIT, alpha=ALPHA, beta=BETA
    )
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        txt = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    colors = re.findall(r"output_memory_space_colors[^\]]*\]", txt.replace("\\22", '"'))
    assert colors == ['output_memory_space_colors": [{"color":0}]'], colors
