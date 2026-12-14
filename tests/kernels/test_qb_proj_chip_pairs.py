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
"""TPU_INDEXER_OVERLAP_QB_PAIRS: the indexer-overlap q_b on a chip's two
TensorCores (`qb_proj_chip_pairs`) vs today's replicated fp8_skinny q_b.

CPU: the flag-off plan is today's function, and the refusal and operand rules.
TPU (8 cores, DCP8): bit for bit `fp8_skinny_matmul` at the served decode rows
4, 5, 8 and 16 on the GLM-5.2 q_b shape, on every core; a positive control
(the halves swapped) must differ.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.mla import absorb_q
from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny

K_DIM, N = 2048, 16384  # GLM-5.2 q_b per DCP8 rank (fp8_skinny TUNED)
AXIS = "dcp"


def _today(x, w_q, w_s):
    return fp8_skinny.fp8_skinny_matmul(x, w_q, w_s)


def _fake_mesh(**shape):
    class _Mesh:
        axis_names = tuple(shape)

    m = _Mesh()
    m.shape = shape
    return m


def test_plan_off_is_todays_fn(monkeypatch):
    monkeypatch.delenv("TPU_INDEXER_OVERLAP_QB_PAIRS", raising=False)
    fn, plan = absorb_q.qbovl_pairs_plan(
        _today,
        qb_mode="pallas",
        mesh=_fake_mesh(dcp=8),
        axis=AXIS,
        num_cores=8,
        chip_pairs_ok=True,
    )
    assert fn is _today and plan is None
    args = (jnp.zeros((4, 8)),) * 3
    assert absorb_q.qbovl_pairs_operands(None, args, None, None, sharded=P(AXIS)) == (
        args,
        None,
    )


@pytest.mark.parametrize(
    "kw,reason",
    [
        (dict(qb_mode="xla"), "mode xla"),
        (dict(num_cores=6, mesh=_fake_mesh(dcp=6)), "world 6"),
        (dict(chip_pairs_ok=False), "do not share a chip"),
        (dict(mesh=_fake_mesh(a=1, b=1, dcp=8)), "more than one"),
    ],
)
def test_plan_refusals_keep_todays_fn(monkeypatch, kw, reason):
    monkeypatch.setenv("TPU_INDEXER_OVERLAP_QB_PAIRS", "1")
    args = dict(
        qb_mode="pallas",
        mesh=_fake_mesh(dcp=8),
        axis=AXIS,
        num_cores=8,
        chip_pairs_ok=True,
    )
    args.update(kw)
    fn, plan = absorb_q.qbovl_pairs_plan(_today, **args)
    assert fn is _today
    assert reason in plan["reason"]


def test_refusal_rules():
    w_q = jnp.zeros((K_DIM, N), jnp.float8_e4m3fn)
    w_s = jnp.zeros((N,), jnp.float32)
    x = jnp.zeros((3, K_DIM), jnp.bfloat16)
    assert "rows 3" in absorb_q.qbovl_pairs_refusal(x, w_q, w_s, num_cores=8)
    x4 = jnp.zeros((4, K_DIM), jnp.float32)
    assert "activation" in absorb_q.qbovl_pairs_refusal(x4, w_q, w_s, num_cores=8)
    x4 = jnp.zeros((4, K_DIM), jnp.bfloat16)
    assert "world 7" in absorb_q.qbovl_pairs_refusal(x4, w_q, w_s, num_cores=7)
    w_bad = jnp.zeros((K_DIM, N), jnp.bfloat16)
    assert "weight" in absorb_q.qbovl_pairs_refusal(x4, w_bad, w_s, num_cores=8)


def test_operands_without_rank_keep_todays_q_b(monkeypatch):
    monkeypatch.setenv("TPU_INDEXER_OVERLAP_QB_PAIRS", "1")
    _, plan = absorb_q.qbovl_pairs_plan(
        _today,
        qb_mode="pallas",
        mesh=_fake_mesh(dcp=8),
        axis=AXIS,
        num_cores=8,
        chip_pairs_ok=True,
    )
    args = (jnp.zeros((4, K_DIM), jnp.bfloat16),) * 3
    assert absorb_q.qbovl_pairs_operands(plan, args, None, None, sharded=P(AXIS)) == (
        args,
        None,
    )


def _require_dcp8_mesh() -> Mesh:
    if jax.default_backend() != "tpu" or len(jax.devices("tpu")) < 8:
        pytest.skip("needs a TPU host with >= 8 cores")
    return Mesh(np.asarray(jax.devices("tpu")[:8]), (AXIS,))


def _inputs(rows, seed):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((rows, K_DIM), np.float32), jnp.bfloat16)
    w_q = jnp.asarray(
        rng.standard_normal((K_DIM, N), np.float32) * 0.3, jnp.float8_e4m3fn
    )
    w_s = jnp.asarray(rng.uniform(0.002, 0.02, N), jnp.float32)
    return x, w_q, w_s


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("rows", absorb_q.QBOVL_PAIRS_ROWS)
def test_matches_fp8_skinny_bit_for_bit(rows):
    mesh = _require_dcp8_mesh()
    x, w_q, w_s = _inputs(rows, seed=rows)
    assert absorb_q.qbovl_pairs_refusal(x, w_q, w_s, num_cores=8) is None

    def body(rank, x, w_q, w_s):
        got = absorb_q.qb_proj_chip_pairs(x, w_q, w_s, rank, axis=AXIS)
        return got[None], _today(x, w_q, w_s)[None]

    rep = NamedSharding(mesh, P())
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(AXIS), P(), P(), P()),
            out_specs=(P(AXIS), P(AXIS)),
            check_vma=False,
        )
    )
    ranks = jax.device_put(jnp.arange(8, dtype=jnp.int32), NamedSharding(mesh, P(AXIS)))
    got, want = fn(ranks, *(jax.device_put(a, rep) for a in (x, w_q, w_s)))
    got = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16))
    want = np.asarray(jax.lax.bitcast_convert_type(want, jnp.uint16))
    assert got.shape == (8, rows, N)
    np.testing.assert_array_equal(got, want)
    # Positive control: the two cores' halves swapped is not today's q_b.
    half = N // 2
    swapped = np.concatenate([got[:, :, half:], got[:, :, :half]], axis=2)
    assert not np.array_equal(swapped, want)


@pytest.mark.parametrize("tokens,padded", [(1, 8), (4, 8), (5, 8), (8, 8), (9, 16)])
def test_pad_rows_helpers(tokens, padded):
    """TPU_DECODE_QB_PAIRS_PAD_ROWS: rows round up to a multiple of 8 with zero
    rows appended, and the decode min-tokens gate drops to 4 (0 stays 0)."""
    assert absorb_q.qb_pairs_pad_rows(tokens) == padded
    x = jnp.ones((tokens, 16), jnp.bfloat16)
    got = np.asarray(absorb_q.pad_rows_for_qb_pairs(x), np.float32)
    assert got.shape == (padded, 16)
    assert (got[:tokens] == 1).all() and (got[tokens:] == 0).all()
    assert absorb_q.qb_pairs_decode_min_tokens(0) == 0
    assert absorb_q.qb_pairs_decode_min_tokens(8) == 4
    assert absorb_q.qb_pairs_decode_min_tokens(2) == 2
