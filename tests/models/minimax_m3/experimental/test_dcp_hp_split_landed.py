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
"""k29_glue "unrot2d" on a row split step: (host devices,
interpret) unrotating the first round's outputs where their all-to-all landed
them, with the decode rows merged in (`msa_dcp_heads.merge_decode_rows_landed`),
gives the bits of the head-major relayout + unrotation + decode-row merge, in
one round and in two (the rounds' branch relays the landed outputs out and
back), with the decode rows the step's first rows or scattered; also with the
unrotation (and the rows' amax) at the end of both branches of the rounds'
cond (`_head_parallel_attend`'s `epilogue`)."""

import os
import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os, sys
    dcp, nreq, scatter = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    # The D tree's knobs plus this step's (plan pins, before the kernels load).
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree(None, dcp_hp_prefill_config="8:16::64", dcp_hp_row_split="1",
               k29_glue="unrot2d")
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H, msa_fp4, msa, sp_quant_rows
    msa_fp4.ROT_INTERPRET = True
    R, Hl, D, S, K = 2, 8, 128, 128, 16
    heads = dcp // R
    C, T, TREAL, ROWS, NDEC = 8, 1024, 1000, 64, 8
    nseq, pool, nblk = 3, 20, 64
    rng = np.random.default_rng(0)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("d")))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    kv = np.stack([np.asarray(msa_fp4.pack_rows(jnp.asarray(
        rng.integers(0, 16, (pool, S, heads * 2 * D)), jnp.uint8))) for _ in range(dcp)])
    sc = rng.uniform(0.01, 0.05, (dcp, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    q = rng.standard_normal((dcp, T, Hl, D)).astype(np.float32)
    dec = rng.standard_normal((dcp, ROWS, Hl * D)).astype(np.float32)
    bt = np.zeros((nseq, C), np.int32); bt[1] = rng.permutation(pool)[:C]; bt[2] = rng.permutation(pool)[:C]
    if nreq == 2:
        nblk = 6 * dcp  # two rounds of an 8-block buffer
    sel = np.full((dcp, T, K), -1, np.int32)
    widths = (64, 16, 32, 16) if nreq == 1 else (24, 16, 20, 16)
    for h in range(heads):
        w = widths[h]
        for t in range(NDEC, TREAL):
            lo = rng.integers(0, nblk - w + 1) if h == 0 else 0
            sel[h * R:(h + 1) * R, t] = np.sort(rng.choice(np.arange(lo, lo + w), K, replace=False))[::-1]
    # Request 0: NDEC decode rows (not head-parallel); then the prefill rows.
    if nreq == 1:
        seq_lens = np.array([8, nblk * S, 0], np.int32); cu = np.array([0, NDEC, TREAL, TREAL], np.int32)
        hp = np.array([False, True, False])
    else:
        seq_lens = np.array([8, nblk * S, nblk * S], np.int32); cu = np.array([0, NDEC, 500, TREAL], np.int32)
        hp = np.array([False, True, True])
    src = np.arange(ROWS, dtype=np.int32)
    if scatter:  # decode rows that are not the step's first rows
        src[:NDEC] = np.arange(TREAL - NDEC, TREAL)
    H._own_selection = lambda candidates, **kw: candidates
    H._run_split_words = lambda *a, **kw: None
    def run(new):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 6 + (P(),) * 5,
                           out_specs=P("d"), check_vma=False)
        def f(rank, q, kv, sc, sel, dec, seq_lens, bt, cu, hp, src):
            tokens = msa.token_positions(T, seq_lens, cu)
            nd = jnp.int32(NDEC)
            between = lambda q, cand: dec[0].astype(jnp.bfloat16)
            epilogue = None
            if new == "epilogue":
                def unrotate(out, x):
                    x = jnp.swapaxes(x.reshape(ROWS, Hl, D), 0, 1)
                    return H.merge_decode_rows_landed(out, x, src, nd, amax=True)
                epilogue = (lambda o: msa_fp4.split_rows_ok(o.shape, o.dtype, ROWS), unrotate)
            out, d = H._head_parallel_attend(
                q[0], kv[0], sc[0], sel[0], seq_lens, bt.reshape(-1), cu, hp, tokens, axis="d",
                rank=rank[0], dcp=dcp, kv_head_replicas=R, sm_scale=D ** -0.5, topk=K,
                interpret=True, between=between, landed=bool(new), epilogue=epilogue)
            if new == "epilogue":
                assert isinstance(out, tuple), type(out)
                out, amax = out
                ref = sp_quant_rows.row_amax(out, interpret=True).reshape(amax.shape)
                out = jnp.where(jnp.all(amax == ref), out, jnp.nan)
            elif new:
                assert out.ndim == 5, out.shape
                out = H.merge_decode_rows_landed(out, d, src, nd)
            else:
                assert out.ndim == 3, out.shape
                rows = msa_fp4.unrotate_head_major(out).reshape(T, -1)
                out = H.merge_decode_rows_flat(rows, d, src, nd)
            assert out.shape == (T, Hl * D), out.shape
            return out[None]
        return np.asarray(f(put(np.arange(dcp, dtype=np.int32)[:, None]), put(jnp.asarray(q, jnp.bfloat16)),
                            put(kv), put(sc), put(sel), put(dec), rep(seq_lens), rep(bt), rep(cu),
                            rep(hp), rep(src)).astype(jnp.float32))
    a = run(False)
    assert np.abs(a[:, NDEC:TREAL - NDEC]).sum() > 0 and np.abs(a[:, src[:NDEC]]).sum() > 0
    for new in (True, "epilogue"):
        b = run(new)
        assert np.array_equal(a, b), (new, float(np.abs(a - b).max()))
    print("OK")
    """
)


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@pytest.mark.parametrize(
    "dcp,nreq,scatter", [(4, 1, 0), (4, 1, 1), (4, 2, 0), (8, 1, 0)]
)
def test_split_landed_same_bits(dcp, nreq, scatter):
    r = subprocess.run(
        [sys.executable, "-c", _E2E, str(dcp), str(nreq), str(scatter)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=3000,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
