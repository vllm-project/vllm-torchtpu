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
"""The DP2 draft's own verify LM head and argmax
(``KernelConfig.verify_lm_head_draft_shapes``): the running argmax over column
steps takes the whole row's first maximum and runner-up (Pallas TPU interpret
mode), and the draft op builds the carried commit's rows the verify built from
its decisions."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.kimi_k3 import sampling
from vllm_torchtpu.megakernel.kimi_k3.decode_ops import Control
from vllm_torchtpu.megakernel.kimi_k3.draft import _batched_fn
from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark, dspark_dp2

pytestmark = pytest.mark.cpu_test


def test_verify_lm_argmax_takes_the_first_maximum():
    rows, hidden, vocab = 16, 2 * dspark_dp2.VERIFY_LM_PART, dspark_dp2.SHARD_VOCAB
    rng = np.random.default_rng(0)
    # Small integers: exact logits, with ties inside and across column steps.
    x = rng.integers(-2, 3, (rows, hidden)).astype(np.float32)
    w = rng.integers(-1, 2, (hidden, vocab)).astype(np.float32)
    w[:, 3000] = w[:, 7]  # a later step's tie with an earlier one
    w[:, 9] = w[:, 7]  # a tie inside a step
    w[:, 4100] = 40.0  # rows whose maximum comes in the last step
    x[::3, :] = 0.0  # all-zero rows: every logit ties
    logits = x @ w

    def kernel(x_ref, w_hbm, best_ref, ident_ref, second_ref, slots, sums, sems):
        dspark_dp2._verify_lm_argmax(
            x_ref,
            w_hbm,
            slots,
            sums,
            best_ref,
            ident_ref,
            second_ref,
            lambda index: sems.at[index],
        )

    shape = (rows, 128)
    with pltpu.force_tpu_interpret_mode():
        best, ident, second = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct(shape, jnp.float32),
                jax.ShapeDtypeStruct(shape, jnp.int32),
                jax.ShapeDtypeStruct(shape, jnp.float32),
            ),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
            scratch_shapes=[
                pltpu.VMEM(
                    (
                        dspark_dp2.VERIFY_LM_SLOTS * dspark_dp2.VERIFY_LM_PART,
                        dspark_dp2.VERIFY_LM_COLUMNS,
                    ),
                    jnp.bfloat16,
                ),
                pltpu.VMEM((rows, dspark_dp2.VERIFY_LM_COLUMNS), jnp.float32),
                pltpu.SemaphoreType.DMA((2 + dspark_dp2.VERIFY_LM_SLOTS,)),
            ],
        )(jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16))
    want_id = np.argmax(logits, axis=1)
    want_best = logits[np.arange(rows), want_id]
    others = logits.copy()
    others[np.arange(rows), want_id] = dspark.NEG
    for lane in (0, 127):
        np.testing.assert_array_equal(np.asarray(ident)[:, lane], want_id)
        np.testing.assert_array_equal(np.asarray(best)[:, lane], want_best)
        np.testing.assert_array_equal(np.asarray(second)[:, lane], others.max(axis=1))


def _counting_fused(
    weights,
    caches,
    positions,
    aux,
    logits,
    vectors,
    bases,
    count,
    anchor,
    verify_lm_head=None,
):
    """A stub of the kernel's acceptance: an unforced request accepts its drafts
    up to the first that differs from ``99``."""
    out = jnp.zeros((bases.shape[0], 128), jnp.int32)
    drafts = vectors[0, :, dspark.OUT_DRAFTS : dspark.OUT_DRAFTS + 3]
    first = jnp.min(jnp.where(drafts != 99, jnp.arange(3), 3), axis=1)
    out = out.at[:, dspark.OUT_COUNT].set(jnp.where(count >= 0, count, first))
    out = out.at[:, dspark.OUT_BONUS].set(anchor)
    return out, caches, positions


def _carried_rows(requests):
    rng = np.random.default_rng(requests)
    R, rows_per, pages, bank = requests, 4, 3, 2 * requests + 2
    control = Control(slots=65, rows=64, pages=pages)
    total = R * rows_per
    ids = rng.integers(0, 1000, 4 * total + R * pages).astype(np.int32)
    drafts = rng.integers(0, 1000, (R, rows_per - 1))
    drafts[::2] = 99  # half the requests' drafts all match
    drafts[1::4, :2] = 99
    vectors = rng.integers(0, 1000, (1, R, 128)).astype(np.int32)
    vectors[0, :, dspark.OUT_DRAFTS : dspark.OUT_DRAFTS + rows_per - 1] = drafts
    slots = ids[2 * total : 3 * total].reshape(R, rows_per)
    group_slots = rng.integers(0, bank // 2, R)
    group_slots[::5] = 0  # padding requests: the null slot
    group_slots[R // 2 :] = np.where(
        group_slots[R // 2 :] == 0, 0, group_slots[R // 2 :] + bank // 2 - 1
    )
    slots[:] = group_slots[:, None]
    forced = np.where(rng.integers(0, 3, R) == 0, 0, -1)
    state = np.concatenate(
        [
            rng.integers(0, 50, 3 * control.slots),
            control.plan(
                [(0, False, 0, 0, (0.0, 1.0, 0, 0))] * R, [np.zeros(pages)] * R
            ),
        ]
    ).astype(np.int32)
    operands = (
        jnp.zeros((1, R, 2, 4, 8), jnp.bfloat16),
        jnp.zeros((1, R, 4), jnp.int32),
        jnp.asarray(vectors),
        jnp.zeros((5, total, 16), jnp.bfloat16),
        jnp.zeros((32, total, 32), jnp.bfloat16),
        jnp.asarray(ids),
        jnp.asarray(state),
        jnp.asarray(np.stack([forced, np.full(R, -1)], 1), jnp.int32),
        jnp.zeros((32, 32, 16), jnp.bfloat16),
    )
    mesh = Mesh(np.asarray(jax.devices()[:32]), ("tp",))
    with pltpu.force_tpu_interpret_mode():
        update = dspark_dp2.make_control_update(
            control, mesh, R, rows_per, carry_bank=bank // 2
        )
        vectors, *_, carried = _batched_fn(
            dspark,
            _counting_fused,
            control,
            (),
            R,
            rows_per,
            control_update=update,
            carry_bank=bank // 2,
        )(*operands)
    counts = np.asarray(vectors)[0, :, dspark.OUT_COUNT]
    assert len(set(counts)) > 2  # forced, matched and missed drafts
    carried = np.asarray(carried)
    share, period = R // 2, bank // 2
    for rank in range(32):
        group = rank // 16
        own = group_slots[group * share : (group + 1) * share]
        accepted = counts[group * share : (group + 1) * share]
        rows = np.arange(share) * rows_per + np.where(own == 0, rows_per - 1, accepted)
        local = np.where(own == 0, 0, own - group * (period - 1))
        want = np.concatenate(
            [local, local + period, rows, rows + share * rows_per]
        ).astype(np.int32)
        np.testing.assert_array_equal(carried[rank], want)


@pytest.mark.parametrize("case", ["greedy", "synthetic", "sampled"])
def test_draft_decided_acceptance(case):
    """A greedy step leaves the counts the matches decide and every bonus to the
    draft (-1); a step with sampled rows decides as verify_acceptance does on
    the projected logits."""
    rng = np.random.default_rng(len(case))
    requests, rows, width = 48, 4, 256  # above TP_SIZE: the replicated sampling path
    logits = rng.normal(size=(requests * rows, width)).astype(np.float32)
    tokens = rng.integers(0, width, (requests, rows)).astype(np.int32)
    positions = rng.integers(0, 9000, requests).astype(np.int32)
    modes = rng.integers(0, 2, requests).astype(np.int32)
    temperature = np.zeros(requests, np.float32)
    if case == "sampled":
        temperature[::3] = 0.7
    parameters = (
        temperature,
        np.ones(requests, np.float32),
        np.zeros(requests, np.int32),
        rng.integers(0, 1 << 30, requests).astype(np.int32),
    )
    synthetic = (1.0, 0.87, 0.5) if case == "synthetic" else None
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))

    def run(decide):
        return np.asarray(
            jax.jit(
                jax.shard_map(
                    decide,
                    mesh=mesh,
                    in_specs=(P(),) * 8,
                    out_specs=P(),
                    check_vma=False,
                )
            )(logits, tokens, positions, modes, *parameters)
        )

    got = run(
        lambda logits, *a: sampling.draft_decided_acceptance(
            lambda: logits, *a[:3], a[3:], synthetic_rates=synthetic, one_reduce=True
        )
    )
    if case == "sampled":
        want = run(
            lambda *a: sampling.verify_acceptance(
                *a[:4], a[4:], synthetic_rates=synthetic, one_reduce=True
            )
        )
        np.testing.assert_array_equal(got, want)
        return
    forced = np.where(modes == 0, 0, -1)
    if synthetic is not None:
        drawn = run(
            lambda *a: sampling.verify_acceptance(
                *a[:4], a[4:], synthetic_rates=synthetic, one_reduce=True
            )
        )[:, 0]
        forced = np.where(modes == 0, 0, drawn)
    np.testing.assert_array_equal(got, np.stack([forced, np.full(requests, -1)], 1))


@pytest.mark.parametrize("requests", [48, 64])
def test_dp2_draft_op_decides_the_carried_rows(requests):
    """With ``carry_bank`` the op (its control kernel, Pallas TPU interpret
    mode, 32 ranks) returns each rank's carried-commit rows, as the verify's
    _finish_verify built them from the same counts."""
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_draft_verify_lm as t; "
        f"t._carried_rows({requests})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
