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
"""TPU_MINIMAX_M3_K29_GLUE "osend": the head-parallel row split's outputs,
copied to their heads' owners by the page-major kernel itself
(`_attend_row_split`'s `out_sent`), land bit for bit as the all-to-all of the
kernel's head-major outputs lands them, landed or head-major, over one and
several chunks. On TPU only: the interpreter does not model remote copies of
the kernel's bitcast output views."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H
from vllm_torchtpu.models.minimax_m3.kernels import msa_prefill_pairs as pairs

R, HL, D, S, K, PAGES, RUN = 2, 8, 128, 128, 16, 40, 8


def _inputs(dcp, tokens, seed):
    """Each KV head's (replica group's) selections, cache and the ranks'
    own query heads of every row; every token selects its own page."""
    rng = np.random.default_rng(seed)
    pos = PAGES * S - tokens + np.arange(tokens)  # the request's last tokens
    own = pos // S
    heads = dcp // R
    sel = np.full((heads, tokens, K), -1, np.int32)
    for h in range(heads):
        for t in range(tokens):
            pick = rng.choice(own[t], size=K - 1, replace=False)
            keep = K - t % 5 if t % 7 else 1  # some see only their own page
            sel[h, t, :keep] = np.concatenate([[own[t]], pick])[:keep]
    nib = rng.integers(0, 16, size=(heads, PAGES, S, 2 * D)).astype(np.uint8)
    kv = np.stack([np.asarray(msa_fp4.pack_rows(jnp.asarray(n))) for n in nib])
    sc = rng.uniform(0.01, 0.03, (heads, PAGES, msa_fp4.SCALE_ROWS, S))
    q = rng.standard_normal((dcp, tokens, HL, D)) * 0.5
    group = np.arange(dcp) // R
    return dict(
        q=q.astype(np.float32).reshape(-1, HL, D),
        kv=kv[group].reshape(-1, *kv.shape[2:]),
        sc=sc[group].astype(np.float32).reshape(-1, *sc.shape[2:]),
        sel=sel[group].reshape(-1, K),
        local=np.tile(own, dcp).astype(np.int32),
        limit=np.tile(pos % S + 1, dcp).astype(np.int32),
    )


def _row_split(dcp, out_split, out_sent):
    """The jitted head-parallel row split over the first `dcp` devices, and
    a function putting `_inputs` on them."""
    mesh = Mesh(np.asarray(jax.devices()[:dcp]), ("d",))
    table = jnp.arange(PAGES, dtype=jnp.int32)

    def per_rank(q, kv, sc, sel, local, limit):
        attend = functools.partial(
            H.pairs_or_tiles,
            None,  # the tile kernel: never taken at an always-page-major threshold
            sm_scale=D**-0.5,
            scale_cache=sc,
            interpret=False,
            identity_table=True,
        )
        out = H._attend_row_split(
            attend, q.astype(jnp.bfloat16), kv, sel, local, limit, table,
            rank=jax.lax.axis_index("d"), replicas=R, block_q=RUN, axis="d",
            dcp=dcp, out_split=out_split, out_sent=out_sent,
        )  # fmt: skip
        return out[None]

    def put(x):
        sharding = NamedSharding(mesh, P("d"))
        keys = ("q", "kv", "sc", "sel", "local", "limit")
        return [jax.device_put(jnp.asarray(x[k]), sharding) for k in keys]

    f = jax.shard_map(
        per_rank, mesh=mesh, in_specs=(P("d"),) * 6, out_specs=P("d"), check_vma=False
    )
    return jax.jit(f), put


@pytest.fixture
def tpu_devices():
    """At least 4 TPU devices (checked at setup: a module-scope check would
    claim the accelerator during collection)."""
    if jax.default_backend() != "tpu" or len(jax.devices()) < 4:
        pytest.skip("remote copies of bitcast views need 4 TPU devices")
    return jax.devices()


@pytest.mark.multichip
@pytest.mark.parametrize("out_split", [False, True])
@pytest.mark.parametrize("tokens,chunk", [(512, 2048), (1024, 256)])
def test_out_send_same_bits(tpu_devices, monkeypatch, tokens, chunk, out_split):
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.5")
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.setattr(pairs, "CHUNK_TOKENS", chunk)  # one or several chunks
    jax.clear_caches()  # plans and kernels traced at another chunk size
    dcp = 8 if len(tpu_devices) >= 8 else 4
    x = _inputs(dcp, tokens, seed=tokens)
    base, put = _row_split(dcp, out_split, out_sent=False)
    sent, _ = _row_split(dcp, out_split, out_sent=True)
    args = put(x)
    base, sent = np.asarray(base(*args)), np.asarray(sent(*args))
    assert np.abs(base.astype(np.float32)).sum() > 0
    np.testing.assert_array_equal(sent.view(np.uint16), base.view(np.uint16))


def test_out_send_needs_page_major_tpu_calls(monkeypatch):
    """Sent outputs refuse a threshold that may keep a call on the tiles
    (which cannot send) and the interpreter (which cannot model the
    kernel's remote copies), before any kernel runs."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE_BF16_QUERIES", True)
    q = jnp.zeros((256, 16, D), jnp.bfloat16)
    keys = jnp.zeros((256, K), jnp.int32)
    tok = jnp.zeros((256,), jnp.int32)
    kv = jnp.zeros((PAGES, S // 8, 4, 2 * D), jnp.uint8)
    sc = jnp.zeros((PAGES, msa_fp4.SCALE_ROWS, S), jnp.float32)
    table = jnp.arange(PAGES, dtype=jnp.int32)
    send = dict(send=("d", 8, R, 0), rank=jnp.zeros((1,), jnp.int32))
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "2")
    with pytest.raises(ValueError, match="every call page-major"):
        H.pairs_or_tiles(
            None, q, kv, keys, tok, tok, table, sm_scale=D**-0.5, scale_cache=sc,
            interpret=True, identity_table=True, **send,
        )  # fmt: skip
    with pytest.raises(ValueError, match="need a TPU"):
        pairs.msa_sparse_attention_lse_pairs(
            q, kv, keys, tok, tok, table, sm_scale=D**-0.5, scale_cache=sc,
            identity_table=True, interpret=True, **send,
        )  # fmt: skip
