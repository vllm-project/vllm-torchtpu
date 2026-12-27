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
"""`msa_dcp_owner_write.owner_write` (interpret mode, over 8 CPU devices in a
subprocess) writes every rank's 4-bit caches with the bytes of
`msa_dcp.msa_write_dcp` over the all-gathered group K/V (the path it
replaces), and gathers its extras as `jax.lax.all_gather` does, directly and
through chip partners: requests on every rank, one crossing a block, a block
whose tokens all land on one rank, padding rows, a shared scale page row."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
)

_WORKER = r"""
import random, sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
from jax._src.state import types as state_types
from jax.experimental.pallas import tpu as pltpu
from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
pin_d_tree(None, msa_write_runs_in_kernel_max_tokens="512")
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp, msa_dcp_gather, msa_dcp_owner_write as ow, msa_fp4)

# The multi-device interpreter cannot index a bitcast ref (the write merge's
# 4-bit pages as 32-bit words): read / write those pages as values instead,
# the same bits (`pltpu.bitcast`), on both sides of the comparison.
class _Words:
    def __init__(self, ref):
        self.ref = ref
    def __getitem__(self, idx):
        return pltpu.bitcast(self.ref[idx[0]], jnp.uint32)[:, 0, :]
    def __setitem__(self, idx, words):
        self.ref[idx[0]] = pltpu.bitcast(words[:, None, :], jnp.uint8)

_bitcast = state_types.TransformedRef.bitcast
def _words_bitcast(self, dtype):
    words = jnp.dtype(dtype) == jnp.uint32 and len(self.shape) == 4
    if words and self.dtype == jnp.uint8:
        return _Words(self)
    return _bitcast(self, dtype)
state_types.TransformedRef.bitcast = _words_bitcast

num_tokens, row0, partners, single = (int(a) for a in sys.argv[1:5])
dcp, reps, D, PAGE, pages = 8, 2, 128, 128, 40
G = dcp // reps
rng = np.random.default_rng(num_tokens + row0 + 7 * single)
num_seqs = num_tokens // 8 - 1  # the last 8 rows are padding
if single:  # every request's new tokens in one rank's block
    lens = rng.integers(2, 60, num_seqs) * 1024 + 3 * PAGE + 16
    lens += rng.integers(0, 100, num_seqs)
else:
    lens = rng.integers(20000, 200000, num_seqs)
    lens[0] = 5 * PAGE + 4  # tokens 125..132 of a block pair: crosses a block
max_seqs = num_seqs + 2
seq_lens = np.zeros(max_seqs, np.int32); seq_lens[:num_seqs] = lens
cu = np.zeros(max_seqs + 1, np.int32)
cu[1 : num_seqs + 1] = 8 * np.arange(1, num_seqs + 1)
cu[num_seqs + 1 :] = cu[num_seqs]
blocks = 200000 // (dcp * PAGE) + 2
tables = rng.integers(0, pages, (max_seqs, blocks)).astype(np.int32)
# Requests never share a page: each new token's page is its request's own.
fresh = iter(rng.permutation(pages))
for i, n in enumerate(lens):
    for b in sorted({(n - 8) // (dcp * PAGE), (n - 1) // (dcp * PAGE)}):
        tables[i, b] = next(fresh)
k_heads = rng.standard_normal((G, num_tokens, D))
k_heads *= rng.uniform(0.1, 4.0, (G, num_tokens, 1))
v_heads = rng.standard_normal((G, num_tokens, D))
ik = rng.standard_normal((num_tokens, D))
bf = lambda x: jnp.asarray(x, jnp.bfloat16)
k_heads, v_heads, ik = bf(k_heads), bf(v_heads), bf(ik)
kv = rng.integers(0, 256, (dcp, pages, PAGE // 8, 4, 2 * G * D), np.uint8)
idx = rng.integers(0, 256, (dcp, pages, PAGE // 8 + 1, 4, D), np.uint8)
scale_rows = max(msa_fp4.SCALE_ROWS, row0 + 2 * G)
sc = rng.uniform(0, 1, (dcp, pages, scale_rows, PAGE)).astype(np.float32)
part = num_tokens // reps
# Rank r = h * reps + j: part j of KV head h's [k | v] rows.
kv_rank = jnp.stack([
    jnp.concatenate([k_heads[r // reps], v_heads[r // reps]], -1)[
        (r % reps) * part : (r % reps + 1) * part]
    for r in range(dcp)])
iq = bf(rng.standard_normal((dcp, part, D)))
q = jnp.asarray(rng.standard_normal((dcp, 8, num_tokens, D)), jnp.float8_e4m3fn)
peers = None
if partners:
    class Core:
        def __init__(self, chip, core):
            self.coords, self.core_on_chip = (*chip, 0), core
    cores = [Core((x, y), c) for x in range(2) for y in range(2) for c in range(2)]
    random.Random(3).shuffle(cores)
    peers = msa_dcp_gather.chip_peers(cores)

mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
S, R = P("dcp"), P()
flat = lambda x: jnp.asarray(x).reshape(-1, *x.shape[2:])

def body(kvr, ik_, iq_, q_, kv_, idx_, sc_, sl, bt, cq, rank):
    out = ow.owner_write(
        kvr, ik_, (iq_, q_), kv_, idx_, msa_fp4.with_row0(sc_, row0), sl, bt, cq,
        rank, axis="dcp", dcp=dcp, reps=reps, peers=peers, interpret=True)
    return out

f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(S,) * 7 + (R,) * 3 + (S,),
                          out_specs=(S,) * 5, check_vma=False))
got = f(flat(kv_rank), jnp.tile(ik, (dcp, 1)), flat(iq), flat(q),
        flat(kv), flat(idx), flat(sc), seq_lens, tables, cu,
        jnp.arange(dcp, dtype=jnp.int32))
got = [np.asarray(x).reshape(dcp, -1, *x.shape[1:]) for x in got]
k_all, v_all = k_heads.transpose(1, 0, 2), v_heads.transpose(1, 0, 2)
written = 0
for r in range(dcp):
    ref = msa_dcp.msa_write_dcp(
        k_all, v_all, ik, jnp.asarray(kv[r]), jnp.asarray(idx[r]), seq_lens, tables, cu,
        rank=r, dcp=dcp, scale_cache=msa_fp4.with_row0(jnp.asarray(sc[r]), row0),
        interpret=True)
    ref = (ref[0], ref[1], msa_fp4.pages_of(ref[2]))
    for name, a, b in zip(("kv", "index", "scale"), got[:3], ref):
        same = np.array_equal(a[r].view(np.uint8), np.asarray(b).view(np.uint8))
        assert same, (r, name)
    written += int((np.asarray(ref[0]) != kv[r]).any(axis=(1, 2, 3)).sum())
assert written >= num_seqs, written  # every request wrote a page somewhere
for r in range(dcp):
    assert np.array_equal(got[3][r].astype(np.float32), np.asarray(iq, np.float32)), r
    assert np.array_equal(got[4][r].astype(np.float32), np.asarray(q, np.float32)), r
# The gathered index-query parts as the group's [T, G, D], the layout
# `ops.msa._gather_group_rows` builds for the scoring op.
parts = got[3][0].astype(np.float32)  # [dcp, part, D]
ref = parts.reshape(G, reps, part, D).transpose(1, 2, 0, 3).reshape(num_tokens, G, D)
assert np.array_equal(np.asarray(ow.group_rows(jnp.asarray(parts), G)), ref)
print("OK", written)
"""


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _run(*args):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=os.path.join(ROOT, "src")
        + os.pathsep
        + ROOT
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
    )
    return subprocess.run(
        [sys.executable, "-c", _WORKER, *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )


@pytest.mark.parametrize(
    "num_tokens,row0,partners,single",
    [
        (128, 0, 0, 0),  # c128 decode, requests spread over the ranks
        (16, 8, 0, 0),  # c32 T=16, a layer's rows of a shared scale page
        (64, 0, 1, 0),  # extras through chip partners
        (48, 0, 0, 1),  # every request's tokens on one rank
        (128, 0, 0, 1),  # 15 runs on one rank
    ],
)
def test_owner_write_matches_gather_then_write(num_tokens, row0, partners, single):
    res = _run(num_tokens, row0, partners, single)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-6000:]
