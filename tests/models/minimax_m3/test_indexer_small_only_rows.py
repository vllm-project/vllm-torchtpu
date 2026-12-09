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
"""TPU_MINIMAX_M3_INDEXER_SMALL_ONLY_ROWS, interpret mode: a decode step of at
most that many folded rows scores every request in the small tile class and
has no large/small conditional; its candidates are the conditional's bit for
bit on a decode-only step. A request long enough to be large is scored by the
small tiles' kernel instead, which scales f32 scores where the large tiles
scale bf16 keys: scores within 1%, the same blocks, near-ties may swap places
(DCP 4, two folded index heads)."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_SMALL_ONLY_ROWS"
DCP, G = 4, 2


def _set(monkeypatch, value):
    # The env is read when block_scores is traced: drop the traces of the
    # last value.
    jax.clear_caches()
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, str(value))


def _candidates(monkeypatch, value):
    _set(monkeypatch, value)
    rng, num_tokens, meta = t._setup(7, DCP)
    layer = t._layer(rng, num_tokens, DCP, G, "fp4")
    return t._full(layer, meta, DCP)[1]


def _has_cond(monkeypatch, value, rows):
    _set(monkeypatch, value)
    num_seqs = t.MAX_SEQS
    q = jax.ShapeDtypeStruct((rows, 1, t.HEAD_DIM), jnp.float32)
    cache = jax.ShapeDtypeStruct((t.PAGES, 32, 4, t.HEAD_DIM), jnp.float8_e4m3fn)
    seq_lens = jax.ShapeDtypeStruct((num_seqs,), jnp.int32)
    tables = jax.ShapeDtypeStruct((num_seqs * 2,), jnp.int32)
    cu = jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32)
    n = jax.ShapeDtypeStruct((), jnp.int32)
    jaxpr = jax.make_jaxpr(
        lambda *a: msa_indexer.block_scores(
            *a, kernel="v2", large_kernel="v2", interpret=True
        )
    )(q, cache, seq_lens, tables, cu, n)
    return "cond[" in str(jaxpr)


def test_no_conditional(monkeypatch):
    monkeypatch.setattr(t, "MAX_SEQS", 12)
    assert _has_cond(monkeypatch, 0, 192)
    assert not _has_cond(monkeypatch, 192, 192)
    assert _has_cond(monkeypatch, 191, 192)


def test_decode_step_bitwise(monkeypatch):
    """12 spec-decode requests (8 tokens, 16 folded rows each; 198 rows with
    the step's padding), so the default step carries the conditional."""
    monkeypatch.setattr(t, "MAX_SEQS", 12)
    monkeypatch.setattr(t, "Q_LENS", [8] * 12)
    monkeypatch.setattr(t, "CTX_LENS", [100 + 30 * i for i in range(12)])
    ref = _candidates(monkeypatch, None)
    out = _candidates(monkeypatch, 384)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))


def test_large_request_same_blocks(monkeypatch):
    """A 70-token chunk (140 folded rows) is large by default; with the knob
    its rows take several small tiles."""
    monkeypatch.setattr(t, "Q_LENS", [70, 8, 8])
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    ref = np.asarray(_candidates(monkeypatch, None))
    out = np.asarray(_candidates(monkeypatch, 384))
    topk = t.TOPK
    blocks = lambda c: c.reshape(c.shape[0], c.shape[1], G, 2, topk)[..., 1, :]
    scores = lambda c: c.reshape(c.shape[0], c.shape[1], G, 2, topk)[..., 0, :]
    np.testing.assert_array_equal(np.sort(blocks(out)), np.sort(blocks(ref)))
    np.testing.assert_allclose(np.sort(scores(out)), np.sort(scores(ref)), rtol=1e-2)
    assert (blocks(out) != blocks(ref)).mean() < 0.01
