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
"""TPU_MINIMAX_M3_HP_EXCHANGE_SELECTED (K28): (host devices, interpret) the
slot bitmap matches numpy; the selected exchange sets exactly the selected
live slots (the others keep a poison pattern) with the full exchange's bits;
and the head-parallel attention over poisoned buffers gives the same output
bits with the flag as without, at DCP 4 (one and two rounds) and DCP 8. The
asynchronous start / wait pair (interpret mode exchanges synchronously) is
checked on TPU."""

import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(
    """
    import os, sys
    dcp, nreq = int(sys.argv[1]), int(sys.argv[2])
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    os.environ["TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES"] = "1"
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4, msa
    rng = np.random.default_rng(0)

    # 1. bitmap vs numpy
    keys = rng.integers(-1, 5000, (3000,)).astype(np.int32)
    words = np.asarray(H.selected_slot_bits(jnp.asarray(keys), 5000, interpret=True))
    got = np.asarray(H.unpack_slot_bits(jnp.asarray(words), 5000))
    exp = np.zeros(5000, bool); exp[keys[keys >= 0]] = True
    assert np.array_equal(got, exp), "bits"

    R, Hl, D, S, K = 2, 8, 128, 128, 16
    heads = dcp // R
    C, T, TREAL = 8, 128, 104
    nseq, pool, nblk = 3, 20, 64
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("d")))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    kv = np.stack([np.asarray(msa_fp4.pack_rows(jnp.asarray(
        rng.integers(0, 16, (pool, S, heads * 2 * D)), jnp.uint8))) for _ in range(dcp)])
    sc = rng.uniform(0.01, 0.05, (dcp, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    ranks = put(np.arange(dcp, dtype=np.int32)[:, None])

    # 2. the kernel alone: random per-head keys over a 2 x 10 page buffer
    part, live = 10, 17
    pages = rng.permutation(pool)[: R * part].astype(np.int32)
    hk = rng.integers(-1, R * dcp * part, (heads, 40)).astype(np.int32)
    H._POISON = (0xA5, 0xFFFFFFFF)  # NaN scale words
    @jax.jit
    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"), P("d"), P("d"), P(), P()),
                       out_specs=(P("d"),) * 4, check_vma=False)
    def kern(rank, kv, sc, pages, hk):
        r = rank[0, 0]
        k = hk[r // R]
        lv = jnp.array([live], jnp.int32)
        sel = H.exchange_selection(k, lv, rank[0], axis="d", dcp=dcp, replicas=R, part=part, interpret=True)
        kw = dict(axis="d", dcp=dcp, replicas=R, head_width=2 * D, interpret=True, scale_cache=sc[0])
        init = H._poison_init(kv[0], sc[0], R * part, dcp, R, 2 * D)
        a, sa = H.exchange_head_pages(kv[0], pages, lv, rank[0], init=init, **kw)
        b, sb = H.exchange_head_pages(kv[0], pages, lv, rank[0], sel=sel, init=init, **kw)
        return a[None], sa[None], b[None], sb[None]
    a, sa, b, sb = (np.asarray(x) for x in kern(ranks, put(kv), put(sc), rep(pages), rep(hk)))
    sa = sa.view(np.uint32)[..., :2, :]; sb = sb.view(np.uint32)[..., :2, :]
    nsel = 0
    for d in range(dcp):
        h = d // R
        want = np.zeros(R * dcp * part, bool); kk = hk[h]; want[kk[kk >= 0]] = True; want[0] = True
        want = want.reshape(R, dcp, part)
        for j in range(R):
            n = int(np.clip((live - j + R - 1) // R, 0, part))
            want[j, :, n:] = False
        nsel += int(want.sum())
        assert np.array_equal(b[d][want], a[d][want]), ("pages", d)
        assert np.all(b[d][~want] == 0xA5), ("unset pages", d)
        assert np.array_equal(sb[d][want], sa[d][want]), ("scales", d)
        assert np.all(sb[d][~want] == 0xFFFFFFFF), ("unset scales", d)
    assert 0 < nsel < dcp * live * dcp, nsel

    # 3. the head-parallel attention, poisoned buffers, flag off vs on
    q = rng.standard_normal((dcp, T, Hl, D)).astype(np.float32)
    bt = np.zeros((nseq, C), np.int32); bt[1] = rng.permutation(pool)[:C]; bt[2] = rng.permutation(pool)[:C]
    if nreq == 2:
        nblk = 6 * dcp
    sel = np.full((dcp, T, K), -1, np.int32)
    widths = (64, 16, 32, 16) if nreq == 1 else (24, 16, 20, 16)
    for h in range(heads):
        w = min(widths[h], nblk)
        for t in range(8, TREAL):
            lo = rng.integers(0, nblk - w + 1) if h == 0 else 0
            sel[h * R:(h + 1) * R, t] = np.sort(rng.choice(np.arange(lo, lo + w), K, replace=False))[::-1]
    if nreq == 1:
        seq_lens = np.array([8, nblk * S, 0], np.int32); cu = np.array([0, 8, TREAL, TREAL], np.int32)
        hp = np.array([False, True, False])
    else:
        seq_lens = np.array([8, nblk * S, nblk * S], np.int32); cu = np.array([0, 8, 56, TREAL], np.int32)
        hp = np.array([False, True, True])
    H._own_selection = lambda candidates, **kw: candidates
    def run():
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 5 + (P(),) * 4,
                           out_specs=P("d"), check_vma=False)
        def f(rank, q, kv, sc, sel, seq_lens, bt, cu, hp):
            tokens = msa.token_positions(T, seq_lens, cu)
            out = H._head_parallel_attend(
                q[0], kv[0], sc[0], sel[0], seq_lens, bt.reshape(-1), cu, hp, tokens, axis="d",
                rank=rank[0], dcp=dcp, kv_head_replicas=R, sm_scale=D ** -0.5, topk=K,
                interpret=True)
            return out[None]
        return np.asarray(f(ranks, put(jnp.asarray(q, jnp.bfloat16)), put(kv), put(sc), put(sel),
                            rep(seq_lens), rep(bt), rep(cu), rep(hp)).astype(jnp.float32))
    os.environ["TPU_MINIMAX_M3_HP_EXCHANGE_SELECTED"] = ""
    a = run()
    os.environ["TPU_MINIMAX_M3_HP_EXCHANGE_SELECTED"] = "1"
    b = run()
    assert H._selected_logged
    assert np.isfinite(a).all() and np.abs(a).sum() > 0
    assert np.array_equal(a, b), float(np.nanmax(np.abs(a - b)))
    print("OK", nsel)
    """
)


@pytest.mark.parametrize("dcp,nreq", [(4, 1), (4, 2), (8, 1)])
def test_selected_exchange_same_bits(dcp, nreq):
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(dcp), str(nreq)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
