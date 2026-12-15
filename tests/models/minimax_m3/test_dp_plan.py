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
"""Decode DP step plan (`dp_plan`) against a NumPy reference."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3 import dp_plan

GROUP, PPR, WIDTH = 8, 64, 6


def _case(rng, num_seqs, reqs, rows_per_req, num_tokens, uniform=True):
    owner = rng.integers(0, GROUP, reqs)
    seq_lens = np.zeros(num_seqs, np.int32)
    seq_lens[:reqs] = rng.integers(100, 5000, reqs)
    n_rows = np.full(reqs, rows_per_req) if uniform else rng.integers(1, rows_per_req + 1, reqs)
    cu = np.zeros(num_seqs + 1, np.int32)
    cu[1 : reqs + 1] = np.cumsum(n_rows)
    cu[reqs + 1 :] = cu[reqs]
    bt = np.zeros((num_seqs, WIDTH), np.int32)
    for s in range(reqs):
        bt[s] = owner[s] * PPR + rng.integers(1, PPR, WIDTH)
    # Classes: [decode-only end, verify end, all].
    d0 = int(rng.integers(0, reqs + 1))
    dist = np.asarray([d0, reqs, reqs], np.int32)
    assert cu[reqs] <= num_tokens
    return cu, seq_lens, bt, dist


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("uniform", [True, False])
def test_plan_matches_reference(seed, uniform):
    rng = np.random.default_rng(seed)
    num_seqs, reqs, rows = 32, int(rng.integers(1, 25)), 8
    # Pad as a runner does: group x the busiest owner's rows (bucketed up).
    cu, sl, bt, dist = _case(rng, num_seqs, reqs, rows, 4096, uniform)
    own = bt[:reqs, 0] // PPR
    per = np.bincount(own, weights=cu[1 : reqs + 1] - cu[:reqs], minlength=GROUP)
    num_tokens = max(GROUP * 8, -(-dp_plan.padded_rows(per, GROUP) // 64) * 64)
    got = dp_plan.plan(
        jnp.asarray(cu), jnp.asarray(sl), jnp.asarray(bt), jnp.asarray(dist),
        num_tokens=num_tokens, group=GROUP, pages_per_rank=PPR,
    )  # fmt: skip
    ref = dp_plan.reference_plan(cu, sl, bt, dist, num_tokens, GROUP, PPR)
    for k, v in ref.items():
        np.testing.assert_array_equal(np.asarray(got[k]), v, err_msg=k)


def test_rows_round_trip():
    rng = np.random.default_rng(1)
    num_seqs, reqs = 16, 11
    cu, sl, bt, dist = _case(rng, num_seqs, reqs, 8, 1024)
    num_tokens = 1024
    p = dp_plan.plan(
        jnp.asarray(cu), jnp.asarray(sl), jnp.asarray(bt), jnp.asarray(dist),
        num_tokens=num_tokens, group=GROUP, pages_per_rank=PPR,
    )  # fmt: skip
    cap = num_tokens // GROUP
    x = jnp.asarray(rng.normal(size=(num_tokens, 4)), jnp.float32)
    shards = [dp_plan.to_owner_rows(x, p["row_src"], jnp.int32(o), cap) for o in range(GROUP)]
    back = np.asarray(dp_plan.to_step_rows(jnp.concatenate(shards), p["row_dst"]))
    real = cu[reqs]
    np.testing.assert_array_equal(back[:real], np.asarray(x)[:real])
    assert not back[real:].any()
    # Every rank's rows are its own requests' rows, in step order.
    own = bt[:reqs, 0] // PPR
    for o in range(GROUP):
        want = [r for s in range(reqs) if own[s] == o for r in range(cu[s], cu[s + 1])]
        got = np.asarray(p["row_src"][o * cap : o * cap + len(want)])
        np.testing.assert_array_equal(got, want)


def test_plan_traced_pages_per_rank():
    # The torch op passes pages_per_rank as a traced int32 input (it is known
    # only once the KV caches are bound; the op is built at model init).
    import jax

    rng = np.random.default_rng(3)
    cu, sl, bt, dist = _case(rng, 32, 17, 8, 1024)
    args = tuple(jnp.asarray(a) for a in (cu, sl, bt, dist))
    static = dp_plan.plan(*args, num_tokens=1024, group=GROUP, pages_per_rank=PPR)
    traced = jax.jit(
        lambda c, s, b, d, p: dp_plan.plan(
            c, s, b, d, num_tokens=1024, group=GROUP, pages_per_rank=p[0]
        )
    )(*args, jnp.asarray([PPR], jnp.int32))
    for k in static:
        np.testing.assert_array_equal(np.asarray(traced[k]), np.asarray(static[k]), err_msg=k)


def _config(parts, tp=8, dcp=1, pp=1):
    import types

    return types.SimpleNamespace(
        additional_config={} if parts is None else {"kv_rank_partitions": parts},
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            pipeline_parallel_size=pp,
        ),
    )


def test_decode_dp_attention_knob():
    # One knob: on iff kv_rank_partitions > 1, which must equal TP at DCP 1.
    assert not dp_plan.decode_dp_attention(_config(None))
    assert not dp_plan.decode_dp_attention(_config(1))
    assert dp_plan.decode_dp_attention(_config(8))
    for bad in (_config(4), _config(8, dcp=8), _config(8, pp=2)):
        with pytest.raises(ValueError, match="kv_rank_partitions"):
            dp_plan.decode_dp_attention(bad)


def test_check_envs(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_SHARED_IN_COMBINE", raising=False)
    monkeypatch.setenv("TPU_MINIMAX_M3_DECODE_GLUE_K25", "fold+merge")
    dp_plan.check_envs()  # ignored: logged only
    monkeypatch.setenv("TPU_MINIMAX_M3_SHARED_IN_COMBINE", "1")
    with pytest.raises(ValueError, match="SHARED_IN_COMBINE"):
        dp_plan.check_envs()
    # The stack default (1, from 4096 rows) on a 512-token decode never applies.
    monkeypatch.setenv("TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS", "4096")
    dp_plan.check_envs(512)
    with pytest.raises(ValueError, match="SHARED_IN_COMBINE"):
        dp_plan.check_envs(8192)


def test_glue_k25_inert_under_dp(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa

    monkeypatch.setenv("TPU_MINIMAX_M3_DECODE_GLUE_K25", "fold+merge")
    monkeypatch.setattr(dp_plan, "_ACTIVE", False)
    assert msa.decode_glue_k25() == {"fold", "merge"}
    monkeypatch.setattr(dp_plan, "_ACTIVE", True)
    assert msa.decode_glue_k25() == frozenset()


def test_plan_max_reqs_bounds_owner_metadata():
    # The partitioned pool caps each owner's requests; the per-owner metadata
    # (and so the SMEM page table) then needs only that many slots.
    rng = np.random.default_rng(5)
    num_seqs, reqs, max_reqs, num_tokens = 32, 20, 3, 1024
    cu, sl, bt, dist = _case(rng, num_seqs, reqs, 8, num_tokens)
    owner = np.repeat(np.arange(GROUP), max_reqs)[:reqs]
    rng.shuffle(owner)
    bt[:reqs] = owner[:, None] * PPR + (bt[:reqs] % PPR)
    args = tuple(jnp.asarray(a) for a in (cu, sl, bt, dist))
    full = dp_plan.plan(*args, num_tokens=num_tokens, group=GROUP, pages_per_rank=PPR)
    capped = dp_plan.plan(
        *args, num_tokens=num_tokens, group=GROUP, pages_per_rank=PPR, max_reqs=max_reqs
    )
    ref = dp_plan.reference_plan(cu, sl, bt, dist, num_tokens, GROUP, PPR, max_reqs)
    for k, v in ref.items():
        np.testing.assert_array_equal(np.asarray(capped[k]), v, err_msg=k)
    assert capped["seq_lens"].shape == (GROUP, max_reqs)
    assert capped["block_tables"].shape == (GROUP, max_reqs * WIDTH)
    for k in ("row_src", "row_dst", "distribution"):
        np.testing.assert_array_equal(np.asarray(capped[k]), np.asarray(full[k]), err_msg=k)
    np.testing.assert_array_equal(
        np.asarray(capped["seq_lens"]), np.asarray(full["seq_lens"])[:, :max_reqs]
    )


def test_owner_slots():
    assert dp_plan.owner_slots(64, 64) == 64
    assert dp_plan.owner_slots(64, 64, 10) == 10
    assert dp_plan.owner_slots(4, 64, 10) == 4
    assert dp_plan.owner_slots(64, 8, 10) == 8
