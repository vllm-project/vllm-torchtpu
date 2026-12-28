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
"""(CPU, interpret, 8 host devices in a subprocess) `msa_dcp_heads.exchange_selection`
returns the selection of all-gathering every rank's candidate lists and merging
them (`msa_dcp.merge_head_candidates`), with score ties and missing candidates."""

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
import sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
pin_d_tree()
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads

rows, ties, missing = int(sys.argv[1]), sys.argv[2] == "1", float(sys.argv[3])
dcp, heads = (int(x) for x in sys.argv[4].split("x"))
topk, max_blocks = 16, 8192
mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
spec = P("dcp")
rank = jnp.arange(dcp, dtype=jnp.int32)

# Rank r's local top-k per head: blocks r mod dcp, scores with ties / -inf.
rng = np.random.default_rng(rows + 10 * int(ties) + int(100 * missing))
scores = rng.standard_normal((dcp, rows, heads, topk)).astype(np.float32)
if ties:
    scores = np.round(scores * 2) / 2
blocks = np.empty((dcp, rows, heads, topk), np.int32)
for r in range(dcp):
    for t in range(rows):
        for h in range(heads):
            picks = rng.choice(max_blocks // dcp, topk, replace=False)
            blocks[r, t, h] = picks * dcp + r
miss = rng.random(scores.shape) < missing
scores[miss] = -np.inf
blocks[miss] = -1
# Each list in pick order (score descending, ties to the lower block, missing
# last), as `candidates_dcp` lists them (dcp_merge_net merges on that).
order = np.lexsort((np.where(blocks < 0, np.iinfo(np.int32).max, blocks), -scores))
scores = np.take_along_axis(scores, order, -1)
blocks = np.take_along_axis(blocks, order, -1)
cands = msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks))
cands = cands.reshape(dcp * rows, heads * 2 * topk)

def run(fn):
    g = jax.shard_map(
        fn, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )
    return np.asarray(jax.jit(g)(cands, rank))

ref = run(
    lambda c, r: msa_dcp.merge_head_candidates(
        jax.lax.all_gather(c, "dcp", axis=0), topk, interpret=True
    )
)
got = run(
    lambda c, r: msa_dcp_heads.exchange_selection(
        c, r[0], axis="dcp", dcp=dcp, topk=topk, interpret=True
    )
)
assert got.shape == ref.shape == (dcp * rows, heads, topk), (got.shape, ref.shape)
np.testing.assert_array_equal(got, ref)

# exchange_keys: the same call returning this rank's page keys, heads in a
# rank-local order, padded rows -1 (as `msa_dcp._attend_selected` builds them).
if msa_dcp_heads.exchange_keys_apply(rows, heads * 2 * topk, dcp=dcp, topk=topk):
    pps, pad = 1024, 16
    seq_id = jnp.asarray(rng.integers(0, 64, rows), jnp.int32)
    valid = jnp.asarray(rng.random(rows) < 0.9)
    order = jnp.asarray(rng.permutation(heads), jnp.int32)

    def keys_ref(c, r):
        sel = msa_dcp.merge_head_candidates(
            jax.lax.all_gather(c, "dcp", axis=0), topk, interpret=True
        )
        sel = jnp.take(sel, order, axis=1)
        mine = (sel >= 0) & (sel % dcp == r[0]) & valid[:, None, None]
        k = jnp.where(mine, seq_id[:, None, None] * pps + sel // dcp, -1)
        return jnp.pad(k, ((0, pad), (0, 0), (0, 0)), constant_values=-1)

    want = run(keys_ref)
    got = run(
        lambda c, r: msa_dcp_heads.exchange_keys(
            c, r[0], jnp.where(valid, seq_id * pps, -1), order, rows=rows + pad,
            axis="dcp", dcp=dcp, topk=topk, interpret=True,
        )
    )
    assert got.shape == want.shape == (dcp * (rows + pad), heads, topk), got.shape
    assert (want == -1).any() and ((want >= 0).any() or missing == 1.0)
    np.testing.assert_array_equal(got, want)
print("OK")
"""


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


# 192: shares padded to a lane tile; 136: shares off a sublane tile (words
# built outside the call), and no send-words block tiles a share
@pytest.mark.parametrize("rows", [128, 192, 136])
@pytest.mark.parametrize("ties,missing", [(False, 0.0), (True, 0.3), (False, 1.0)])
@pytest.mark.parametrize("layout", ["8x4", "2x2"])  # DCP ranks x KV heads
def test_exchange_selection_matches_gather_merge(rows, ties, missing, layout):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=os.path.join(ROOT, "src"),
    )
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER,
            str(rows),
            str(int(ties)),
            str(missing),
            layout,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]
