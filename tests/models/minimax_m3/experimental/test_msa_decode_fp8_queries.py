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
"""4-bit qk8 decode calls take e4m3 queries (dcp_q_gather_fp8):
the outputs are bf16 and bit for bit those of the same call on the bf16
queries, which it casts to e4m3 itself; other calls refuse e4m3 queries.
INTERPRET=0 runs the kernels on a TPU (the in-kernel cast against XLA's)."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse,
    msa_dcp_heads,
    msa_fp4,
)

INTERPRET = os.environ.get("INTERPRET", "1") == "1"
S, D, K, HG, G = 128, 128, 16, 16, 4

# The decode leg's served MSA decode settings (on the D tree's knobs).
DECODE_KNOBS = {
    "msa_decode_opt": "pair+rows",
    "msa_decode_one_call": "1",
    "msa_decode_work_list_kernel": "1",
    "msa_decode_qk8_min_tokens": "16",
}


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@pytest.fixture
def decode_env(monkeypatch):
    pin_d_tree(monkeypatch, **DECODE_KNOBS)
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    jax.clear_caches()
    yield monkeypatch
    jax.clear_caches()


def make(T, seed):
    rng = np.random.default_rng(seed)
    pool, nkeys = 64, 48
    sel = np.full((T, G, K), -1, np.int32)
    for t0 in range(0, T, 8):
        union = rng.choice(nkeys, size=(t0 // 8) % 12 + 2, replace=False)
        for t in range(t0, t0 + 8):
            for g in range(G):
                m = int(rng.integers(1, len(union) + 1))
                sel[t, g, :m] = rng.choice(union, size=m, replace=False)
    pos = rng.integers(0, 4000, size=T)
    local = sel[:, 0, 0].copy()
    ll = (pos % S + 1).astype(np.int32)
    pt = rng.permutation(pool)[:nkeys].astype(np.int32)
    q = jnp.asarray(rng.standard_normal((T, G * HG, D)) * 1.5, jnp.bfloat16)
    nib = jnp.asarray(rng.integers(0, 16, size=(pool, S, G * 2 * D)), jnp.uint8)
    kv = msa_fp4.pack_rows(nib)
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, size=(pool, msa_fp4.scale_rows(G), S)), jnp.float32
    )
    return (
        q,
        (kv, jnp.asarray(sel), jnp.asarray(local), jnp.asarray(ll), jnp.asarray(pt)),
        sc,
    )


def run(q, rest, sc):
    out, lse = msa_attention_lse.msa_sparse_attention_lse_heads(
        q,
        *rest,
        scale_cache=sc,
        sm_scale=D**-0.5,
        block_q=8,
        pages_per_step=16,
        interpret=INTERPRET,
        head_major=True,
    )
    return np.asarray(jax.device_get(out)), np.asarray(jax.device_get(lse))


# VMEM-block queries (< 128 tokens) and HBM-streamed ones; more on a TPU.
TOKENS = [32, 128] if INTERPRET else [16, 48, 128, 192, 448]


@pytest.mark.parametrize("T", TOKENS)
def test_e4m3_queries_bitwise(decode_env, T):
    q, rest, sc = make(T, 7 + T)
    out_b, lse_b = run(q, rest, sc)
    out_8, lse_8 = run(q.astype(jnp.float8_e4m3fn), rest, sc)
    assert out_8.dtype == out_b.dtype == jnp.bfloat16
    assert np.isfinite(out_b.astype(np.float32)).all()
    np.testing.assert_array_equal(out_8.view(np.uint16), out_b.view(np.uint16))
    np.testing.assert_array_equal(lse_8, lse_b)


def test_e4m3_queries_need_qk8(decode_env):
    model_plan.pin_value("msa_decode_qk8_min_tokens", "64", decode_env)
    q, rest, sc = make(32, 3)
    with pytest.raises(ValueError, match="qk8"):
        run(q.astype(jnp.float8_e4m3fn), rest, sc)


@pytest.mark.parametrize(
    "spec,qk8,tokens,want",
    [
        ("128-512", "16", [16, 48, 96, 128, 192, 512], [0, 0, 0, 1, 1, 1]),
        ("1-48,128-512", "16", [8, 16, 48, 64, 128], [0, 1, 1, 0, 1]),
        ("128-512", "0", [128, 192], [0, 0]),
        ("", "16", [192], [0]),
        ("1-1024", "16", [512, 1024], [1, 0]),
    ],
)
def test_q_gather_fp8_gate(monkeypatch, spec, qk8, tokens, want):
    model_plan.pin_value(msa_dcp_heads.Q_GATHER_FP8_SLOT, spec, monkeypatch)
    model_plan.pin_value("msa_decode_qk8_min_tokens", qk8, monkeypatch)
    assert [int(msa_dcp_heads.q_gather_fp8(t)) for t in tokens] == want


def test_q_gather_fp8_bad_spec(monkeypatch):
    model_plan.pin_value(msa_dcp_heads.Q_GATHER_FP8_SLOT, "128", monkeypatch)
    with pytest.raises(ValueError):
        msa_dcp_heads.q_gather_fp8(128)


@pytest.mark.parametrize(
    "fence,fp8,tokens,want",
    [
        ("1", "128-512", [96, 128, 512], [0, 1, 1]),
        ("0", "128-512", [128], [0]),
        ("1", "", [192], [0]),
    ],
)
def test_q_after_kv_gate(monkeypatch, fence, fp8, tokens, want):
    model_plan.pin_value(msa_dcp_heads.Q_AFTER_KV_SLOT, fence, monkeypatch)
    model_plan.pin_value(msa_dcp_heads.Q_GATHER_FP8_SLOT, fp8, monkeypatch)
    model_plan.pin_value("msa_decode_qk8_min_tokens", "16", monkeypatch)
    assert [int(msa_dcp_heads.q_after_kv(t)) for t in tokens] == want
