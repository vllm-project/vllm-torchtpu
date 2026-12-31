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
"""Tests for the GLM-5.3-Flash indexer key-side kernel (`key_write.py`).

The CPU tests run the kernel in interpret mode against the XLA write op with
the pool's bf16 rounds elided (``kpool.pool_compress(round_bf16=False)``),
which is what XLA computes on TPU; the TPU test checks the kernel against the
compiled XLA write op itself. Both compare the whole ``aux`` owner bitwise.
"""

import functools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.glm53_dsa_pool_layout import glm53_dsa_pool_layout
from vllm_torchtpu.kernels.glm53_dsa import key_write, kpool
from vllm_torchtpu.layers.adapter.custom_ops.glm53_dsa_indexer_op import (
    Glm53DsaIndexerSpec,
    glm53_dsa_indexer_write,
)

D = 128
SEQS = 8
PAGES = 16
BLOCKS = 40


def _wide_decode_phase(s: int) -> int:
    """Pool phase of request s: tile 1 (rows 128-255) completes no pool."""
    return s % 3 if 128 <= s < 256 else s % 4


# name -> (tokens, [(request, first position, rows)]): decode rows that do and
# do not complete a pool (earlier tokens from the ring), verify windows,
# prefill chunks that start mid-pool and cross blocks, padding, a request
# whose block is past the pool (its rows write nothing), a decode step with as
# many requests as rows (k and gate arrive in VMEM), and a decode step of three
# record tiles whose middle one completes nothing.
CASES = {
    "one": (1, [(0, 4 * 777 + 3, 1)]),
    "decode": (16, [(s, 4 * (300 + 41 * s) + s % 4, 1) for s in range(SEQS)]),
    "verify": (32, [(s, 2001 + 5 * s, 4) for s in range(SEQS)]),
    "prefill": (
        2048,
        [(0, 1022, 1100), (1, 5, 600), (2, 3, 2), (3, 4093, 1), (4, 2047, 9)],
    ),
    "mixed": (2048, [(s, 3000 + 7 * s, 1) for s in range(SEQS - 1)] + [(7, 0, 1990)]),
    "decode_full": (128, [(s, 4 * (500 + 3 * s) + (s * 7) % 4, 1) for s in range(128)]),
    "decode_wide": (
        384,
        [(s, 4 * (300 + 7 * s) + _wide_decode_phase(s), 1) for s in range(300)],
    ),
}


def _layout(num_speculative_tokens=0):
    return glm53_dsa_pool_layout(
        block_size=1024,
        kda_local_heads=8,
        kda_head_dim=128,
        kda_conv_kernel_size=4,
        num_speculative_tokens=num_speculative_tokens,
    )


def _spec(layout):
    return Glm53DsaIndexerSpec(layout, 32, D, 512, PAGES * 1024, 1)


def _inputs(name: str, layout):
    tokens, reqs = CASES[name]
    rng = np.random.default_rng(len(name))
    seqs = max(SEQS, len(reqs))
    table = np.full((seqs, PAGES), -1, np.int32)
    need = sorted(
        {(s, p) for s, st, c in reqs for p in range(st // 1024, (st + c) // 1024 + 1)}
    )
    blocks = max(BLOCKS, len(need) + 8)
    for (s, p), b in zip(need, rng.permutation(blocks)):
        table[s, p] = b
    if len(reqs) > 1:
        s, st, c = reqs[1]
        table[s, (st + c - 1) // 1024] = blocks + 3
    pos = np.zeros(tokens, np.int32)
    qsl = [0]
    seq_lens = np.zeros(seqs, np.int32)
    tables = np.full((seqs, PAGES), -1, np.int32)
    for i, (s, st, c) in enumerate(reqs):
        pos[qsl[-1] : qsl[-1] + c] = np.arange(st, st + c)
        qsl.append(qsl[-1] + c)
        seq_lens[i] = st + c
        tables[i] = table[s]
    qsl += [qsl[-1]] * (seqs + 1 - len(qsl))
    aux = rng.integers(0, 2**32, (blocks, layout.aux_rows, D), dtype=np.uint64)
    aux = aux.astype(np.uint32)
    ring = rng.standard_normal((blocks, layout.ring_size, 2 * D))
    ring = ring.astype(ml_dtypes.bfloat16).view(np.uint16)
    ring = ring.reshape(blocks, layout.ring_size, D, 2).view(np.uint32)[..., 0]
    aux[:, layout.ring_row0 : layout.ring_row0 + layout.ring_size] = ring
    k = rng.standard_normal((tokens, D))
    gate = rng.standard_normal((tokens, D)) * 2
    return (
        jnp.asarray(aux),
        jnp.asarray(k, jnp.bfloat16),
        jnp.asarray(gate, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((layout.kpool, D)), jnp.float32),
        jnp.asarray(pos),
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(qsl, jnp.int32),
        jnp.asarray([0, 0, len(reqs)], jnp.int32),
    )


@pytest.mark.parametrize(
    "name, num_speculative_tokens",
    [(name, 0) for name in CASES] + [("decode", 3), ("verify", 3), ("prefill", 3)],
)
def test_key_write_interpret_bit_exact(name, num_speculative_tokens, monkeypatch):
    layout = _layout(num_speculative_tokens)
    args = _inputs(name, layout)
    write = functools.partial(glm53_dsa_indexer_write, spec=_spec(layout))
    got = jax.jit(functools.partial(write, use_kernels=True, interpret=True))(*args)
    monkeypatch.setattr(
        kpool, "pool_compress", functools.partial(kpool.pool_compress, round_bf16=False)
    )
    want = jax.jit(functools.partial(write, use_kernels=False))(*args)
    changed = np.asarray(want) != np.asarray(args[0])
    assert (
        changed[:, : layout.index_k_rows].any() and changed[:, layout.ring_row0 :].any()
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_key_write_supports_whole_row_pages_that_fit_vmem():
    assert key_write.supports(_layout(), 8192, 32)
    # Steps whose decode scratch does not fit run without the decode path.
    assert key_write.supports(_layout(), 16384, 256)
    assert key_write.supports(_layout(), 2048, 512)
    small = glm53_dsa_pool_layout(
        block_size=64, kda_local_heads=1, kda_head_dim=16, kda_conv_kernel_size=4
    )
    assert not key_write.supports(small, 32, 32)
    # A page buffer per (request, block) segment: 512 requests outgrow VMEM.
    assert not key_write.supports(_layout(), 8192, 512)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "name, num_speculative_tokens",
    [(name, 0) for name in CASES] + [("decode", 3), ("verify", 3), ("prefill", 3)],
)
def test_tpu_key_write_matches_xla(name, num_speculative_tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    layout = _layout(num_speculative_tokens)
    args = _inputs(name, layout)
    write = functools.partial(glm53_dsa_indexer_write, spec=_spec(layout))
    got = jax.jit(functools.partial(write, use_kernels=True))(*args)
    want = jax.jit(functools.partial(write, use_kernels=False))(*args)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
