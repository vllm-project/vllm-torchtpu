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
"""The fused top-p threshold search on the 8 cores of one host, against the
unfused search it replaces (`top_k_top_p.vocab_parallel_topp_threshold` with
the small collectives armed): per radix round, `vp_topp_cand_mass` on each
core's shard, the one-shot f32 all-reduce of the candidate masses, and the
digit of `top_k_top_p._int32_bsearch`. The thresholds must agree bit for bit;
a search one round short must not."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels import vp_spec_verify_pallas as vp
from vllm_torchtpu.kernels.experimental.small_collectives import all_reduce as ar

from .oracle import AXIS, N

pytestmark = pytest.mark.multichip

SHARD = 19456  # GLM-5.2's vocabulary shard at TP8, 256-column padded


def _unfused(p, top_p, rank, radix_bits, low_skip_bits, drop_rounds=0):
    cur = jnp.zeros((p.shape[0],), jnp.int32)
    hi, rounds = 30, 0
    while hi > low_skip_bits:
        width = min(radix_bits, hi - low_skip_bits)
        shift = hi - width
        hi = shift
        rounds += 1
        if rounds > (30 - low_skip_bits) // radix_bits - drop_rounds:
            continue
        cand = cur[None, :] | (
            jnp.arange(1, 1 << width, dtype=jnp.int32)[:, None] << shift
        )
        local = vp.vp_topp_cand_mass(p, jax.lax.bitcast_convert_type(cand, jnp.float32))
        numel = local.size
        block = jnp.pad(local.reshape(-1), (0, -numel % 1024)).reshape(-1, 128)
        total = ar.small_all_reduce(
            block, num_cores=N, axis=AXIS, rank=rank, form="oneshot"
        )
        total = total.reshape(-1)[:numel].reshape(local.shape)
        digit = jnp.sum((~(total < top_p[None, :])).astype(jnp.int32), axis=0)
        cur = cur | (digit << shift)
    return jax.lax.bitcast_convert_type(cur, jnp.float32)


def _fused(p, top_p, rank, radix_bits, low_skip_bits):
    return vp.vp_topp_threshold_search(
        p,
        top_p,
        rank,
        num_cores=N,
        axis=AXIS,
        collective_id=ar.COLLECTIVE_ID,
        radix_bits=radix_bits,
        low_skip_bits=low_skip_bits,
    )


def _inputs(kind, rows, seed):
    rng = np.random.default_rng(seed)
    cols = N * SHARD
    if kind == "peaked":
        logits = rng.standard_normal((rows, cols)) * 2.0
        logits[:, rng.integers(0, cols, 8)] += 12.0
    elif kind == "flat":
        logits = rng.standard_normal((rows, cols)) * 0.3
    else:  # "ties": few distinct values, many equal probabilities at the boundary
        logits = np.round(rng.standard_normal((rows, cols)) * 2.0)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p = (p / p.sum(-1, keepdims=True)).astype(np.float32)
    top_p = rng.uniform(0.5, 0.99, rows).astype(np.float32)
    return p.reshape(rows, N, SHARD).transpose(1, 0, 2), top_p


def _run(mesh, fn, shards, top_p, *args):
    n, rows, width = shards.shape
    spec = NamedSharding(mesh, P(AXIS))
    p = jax.device_put(jnp.asarray(shards).reshape(n * rows, width), spec)
    tp = jax.device_put(jnp.asarray(np.tile(top_p, n)), spec)
    rank = jax.device_put(jnp.arange(n, dtype=jnp.int32), spec)
    out = jax.jit(
        jax.shard_map(
            lambda a, b, r: fn(a, b, r, *args),
            mesh=mesh,
            in_specs=(P(AXIS), P(AXIS), P(AXIS)),
            out_specs=P(AXIS),
            check_vma=False,
        )
    )(p, tp, rank)
    return np.asarray(out).reshape(n, rows)


# (3, 0): the served schedule. (2, 0) and (4, 18): other mass layouts (3 and
# 15 candidates). (3, 15) is a kernel case only: serving switches a 3-bit
# search with 15 low bits skipped to 4 bits, which the fused search refuses.
@pytest.mark.parametrize("kind", ["peaked", "flat", "ties"])
@pytest.mark.parametrize("rows", [5, 96])
@pytest.mark.parametrize("schedule", [(3, 0), (2, 0), (3, 15), (4, 18)])
def test_fused_search_is_the_unfused_search(mesh, kind, rows, schedule):
    if not vp.topp_search_fits(rows, SHARD, *schedule):
        pytest.skip("the fused search does not take this schedule at these rows")
    shards, top_p = _inputs(kind, rows, seed=rows + len(kind))
    want = _run(mesh, _unfused, shards, top_p, *schedule)
    got = _run(mesh, _fused, shards, top_p, *schedule)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    assert (got == got[0]).all(), "every core holds the same thresholds"


# Verify row counts the served decode buckets trace (trimmed draft slots plus
# bonus rows), every row-block split of the two halves.
@pytest.mark.parametrize(
    "rows,schedule",
    [(r, (3, 0)) for r in (24, 48, 60, 72, 84, 128, 144)] + [(64, (4, 18))],
)
def test_fused_search_at_other_row_counts(mesh, rows, schedule):
    assert vp.topp_search_fits(rows, SHARD, *schedule)
    shards, top_p = _inputs("peaked", rows, seed=rows)
    want = _run(mesh, _unfused, shards, top_p, *schedule)
    got = _run(mesh, _fused, shards, top_p, *schedule)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def test_a_search_one_round_short_fails(mesh):
    shards, top_p = _inputs("peaked", 96, seed=7)
    short = _run(mesh, _unfused, shards, top_p, 3, 0, 1)
    got = _run(mesh, _fused, shards, top_p, 3, 0)
    assert np.any(got.view(np.uint32) != short.view(np.uint32))


def test_fits_only_the_schedules_the_per_round_path_sums_with_the_kernel():
    assert vp.topp_search_fits(96, SHARD, 3, 0)
    assert not vp.topp_search_fits(96, SHARD, 1, 0)  # XLA's row reduce there
    assert not vp.topp_search_fits(8, SHARD, 5, 0)  # past MAX_CAND: XLA's too
    assert not vp.topp_search_fits(96, SHARD, 3, 30)  # nothing left to search
    assert not vp.topp_search_fits(96, SHARD, 4, 15)  # 15 bits: no whole digits
    assert not vp.topp_search_fits(336, vp.MAX_N_PAD, 2, 0)  # shard over VMEM cap
