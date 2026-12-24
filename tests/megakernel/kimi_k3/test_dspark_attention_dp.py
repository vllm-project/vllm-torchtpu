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
"""DSpark under attention DP: verify-row placement, drafting a wide verify in
parts (the MLA draft's parts take each group's requests), and the schedules
each layout accepts."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.kimi_k3.decode import KimiDecoder
from vllm_torchtpu.megakernel.kimi_k3.decode_ops import (
    Control,
    DecodeOps,
    decode_batch_sizes,
    dp_batch_sizes,
    dp_group_rows,
    from_dp_group_rows,
)
from vllm_torchtpu.megakernel.kimi_k3.draft import DsparkDraft, _batched_fn
from vllm_torchtpu.megakernel.kimi_k3.draft_mla import MlaDsparkDraft
from vllm_torchtpu.megakernel.kimi_k3.draft_mla import _batched_fn as _mla_batched_fn
from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark, dspark_dp2
from vllm_torchtpu.megakernel.kimi_k3.program import spec_tokens_per_batch

pytestmark = pytest.mark.cpu_test


def _stub_fused(weights, caches, positions, aux, logits, vectors, bases, count, anchor):
    out = jnp.zeros((bases.shape[0], 128), jnp.int32)
    out = out.at[:, dspark.OUT_COUNT].set(count).at[:, dspark.OUT_BONUS].set(anchor)
    # Outputs that depend on each request's own verify rows.
    out = out.at[:, 40].set(aux[0, :: dspark.ROWS, 0].astype(jnp.int32))
    out = out.at[:, 41].set(logits[0, :, 0, 0].astype(jnp.int32))
    return out, caches + 1, positions + bases[None, :, None]


@pytest.mark.parametrize("verified", [24, 32])
def test_drafting_in_parts_matches_one_call(verified):
    rng = np.random.default_rng(verified)
    rows_per, pages = 4, 3
    control = Control(slots=65, rows=64, pages=pages)
    slots = rng.permutation(np.arange(1, 65))[:verified]
    slots[[3, verified - 2]] = 0  # padding requests share the null slot
    entries = [
        (
            int(s),
            i % 3 == 0,
            int(rng.integers(5, 999)),
            int(rng.integers(9, 9000)),
            (0.0, 1.0, 0, 0),
        )
        for i, s in enumerate(slots)
    ]
    plan = control.plan(entries, [np.arange(pages, dtype=np.int32)] * verified)
    state = np.concatenate([rng.integers(0, 50, 3 * control.slots), plan]).astype(
        np.int32
    )
    total = verified * rows_per
    ids = jnp.asarray(rng.integers(0, 1000, 4 * total + verified * pages), jnp.int32)
    aux = jnp.asarray(rng.integers(0, 99, (5, total, 16)), jnp.bfloat16)
    logits = jnp.asarray(rng.integers(0, 99, (32, total, 32)), jnp.float32)
    decisions = jnp.asarray(
        np.stack(
            [rng.integers(0, rows_per, verified), rng.integers(0, 999, verified)], 1
        ),
        jnp.int32,
    )

    def draft(requests, first, state):
        fn = _batched_fn(
            dspark, _stub_fused, control, (), requests, rows_per, first, verified
        )
        return fn(
            jnp.zeros((1, requests, 2, 4, 8), jnp.bfloat16),
            jnp.zeros((1, requests, 4), jnp.int32),
            jnp.zeros((1, requests, 128), jnp.int32),
            aux,
            logits,
            ids,
            state,
            decisions,
        )

    whole = draft(verified, 0, jnp.asarray(state))
    parts, part_state = [], jnp.asarray(state)
    for first, requests in DsparkDraft.parts(verified, rows_per):
        out = draft(requests, first, part_state)
        parts.append(out)
        part_state = out[4]
    np.testing.assert_array_equal(
        np.concatenate([p[0] for p in parts], axis=1), whole[0]
    )
    np.testing.assert_array_equal(np.concatenate([p[3] for p in parts]), whole[3])
    np.testing.assert_array_equal(part_state, whole[4])


@pytest.mark.parametrize("requests,rows_per", [(2, 8), (4, 4), (24, 4), (64, 4)])
def test_dp2_control_update_kernel_matches_the_xla_updates(requests, rows_per):
    """dspark_dp2.make_control_update (Pallas TPU interpret mode) against the
    op's XLA updates, with slots shared (last request wins), null, negative
    and out of range, and accepted counts outside 0..rows_per - 1."""
    rng = np.random.default_rng(requests * 10 + rows_per)
    R, pages = requests, 3
    control = Control(slots=65, rows=64, pages=pages)
    slots = rng.integers(-2, 68, R)
    slots[: max(1, R // 4)] = slots[-1]
    slots[R // 2] = -1
    slots[1] = 0
    entries = [
        (
            int(s),
            i % 3 == 0,
            int(rng.integers(5, 999)),
            int(rng.integers(9, 9000)),
            (0.0, 1.0, 0, 0),
        )
        for i, s in enumerate(slots)
    ]
    plan = control.plan(entries, [np.arange(pages, dtype=np.int32)] * R)
    state = np.concatenate([rng.integers(0, 50, 3 * control.slots), plan]).astype(
        np.int32
    )
    total = R * rows_per
    operands = (
        jnp.zeros((1, R, 2, 4, 8), jnp.bfloat16),
        jnp.zeros((1, R, 4), jnp.int32),
        jnp.zeros((1, R, 128), jnp.int32),
        jnp.asarray(rng.integers(0, 99, (5, total, 16)), jnp.bfloat16),
        jnp.asarray(rng.integers(0, 99, (32, total, 32)), jnp.float32),
        jnp.asarray(rng.integers(0, 1000, 4 * total + R * pages), jnp.int32),
        jnp.asarray(state),
        jnp.asarray(
            np.stack(
                [rng.integers(-rows_per - 2, rows_per + 3, R), rng.integers(0, 999, R)],
                1,
            ),
            jnp.int32,
        ),
    )
    expected = _batched_fn(dspark, _stub_fused, control, (), R, rows_per)(*operands)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    with pltpu.force_tpu_interpret_mode():
        update = dspark_dp2.make_control_update(control, mesh, R, rows_per)
        got = _batched_fn(
            dspark, _stub_fused, control, (), R, rows_per, control_update=update
        )(*operands)
    for want, have in zip(expected, got, strict=True):
        np.testing.assert_array_equal(np.asarray(have), np.asarray(want))


@pytest.mark.parametrize("requests,rows_per", [(2, 8), (4, 4), (32, 4), (64, 4)])
def test_dp2_control_update_chains_the_enter_operand(requests, rows_per):
    """make_control_update's chain_enter (Pallas TPU interpret mode): the same
    emitted tokens and control, and the next ids and packet equal
    make_enter_operand's on that control, the call's vectors and the modes,
    with resets, shared, null and out-of-range slots."""
    rng = np.random.default_rng(requests + rows_per)
    R, pages = requests, 3
    control = Control(slots=65, rows=64, pages=pages)
    slots = rng.integers(-2, 68, R)
    slots[: max(1, R // 4)] = slots[-1]
    slots[1] = 0
    entries = [
        (
            int(s),
            i % 3 == 0,
            int(rng.integers(5, 999)),
            int(rng.integers(9, 9000)),
            (0.0, 1.0, 0, 0),
        )
        for i, s in enumerate(slots)
    ]
    plan = control.plan(entries, [rng.integers(0, 99, pages)] * R)
    state = np.concatenate([rng.integers(0, 50, 3 * control.slots), plan]).astype(
        np.int32
    )
    total = R * rows_per
    vectors = np.asarray(rng.integers(-5, 1 << 20, (R, 128)), np.int32)
    vectors[:, dspark.OUT_COUNT] = rng.integers(-rows_per - 1, rows_per + 2, R)
    ids = jnp.asarray(rng.integers(0, 1000, 4 * total + R * pages), jnp.int32)
    modes = jnp.asarray(rng.integers(0, 2, R), jnp.int32)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    with pltpu.force_tpu_interpret_mode():
        update = dspark_dp2.make_control_update(control, mesh, R, rows_per)
        want = update(jnp.asarray(vectors), ids, jnp.asarray(state))
        chained = dspark_dp2.make_control_update(
            control, mesh, R, rows_per, chain_enter=True
        )
        got = chained(jnp.asarray(vectors), ids, jnp.asarray(state), modes)
        enter = dspark_dp2.make_enter_operand(control, mesh, R, rows_per, True)
        want = (*want, *enter(want[1], jnp.asarray(vectors), modes))
    assert len(got) == len(want) == 4
    for have, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(have), np.asarray(expected))


@pytest.mark.parametrize("requests,rows_per", [(2, 8), (32, 4), (64, 4)])
def test_dp2_draft_op_takes_the_runner_rows(requests, rows_per):
    """_batched_fn's row_take (the control kernel's runner_rows, Pallas TPU
    interpret mode): the tokens in the runner's rows, as KimiDecoder._row_take
    gathers the op's emitted rows (the blank row -1; negative and out-of-range
    indices wrap once, then clamp)."""
    rng = np.random.default_rng(requests)
    R, pages = requests, 3
    control = Control(slots=65, rows=64, pages=pages)
    total = R * rows_per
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
        jnp.zeros((1, R, 128), jnp.int32),
        jnp.zeros((5, total, 16), jnp.bfloat16),
        jnp.zeros((32, total, 32), jnp.float32),
        jnp.asarray(rng.integers(0, 1000, 4 * total + R * pages), jnp.int32),
        jnp.asarray(state),
        jnp.asarray(
            np.stack([rng.integers(0, rows_per, R), rng.integers(0, 999, R)], 1),
            jnp.int32,
        ),
    )
    index = rng.integers(0, R + 1, 64)
    index[:6] = [R, -1, -R - 1, -R - 3, R + 4, 0]
    index = jnp.asarray(index, jnp.int32)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    with pltpu.force_tpu_interpret_mode():
        update = dspark_dp2.make_control_update(control, mesh, R, rows_per)
        emitted, state_out = _batched_fn(
            dspark, _stub_fused, control, (), R, rows_per, control_update=update
        )(*operands)[3:5]
        take = dspark_dp2.make_control_update(
            control, mesh, R, rows_per, runner_rows=index.shape[0]
        )
        taken, taken_state = _batched_fn(
            dspark,
            _stub_fused,
            control,
            (),
            R,
            rows_per,
            control_update=take,
            row_take=True,
        )(*operands, index)[3:5]
    blank = jnp.full((1, dspark.ROWS), -1, jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(taken), np.asarray(jnp.concatenate((emitted, blank))[index])
    )
    np.testing.assert_array_equal(np.asarray(taken_state), np.asarray(state_out))
    assert (np.asarray(taken)[0] == -1).all()


def _stub_mla_fused(
    weights, pools, aux, logits, previous, bases, count, anchor, tables
):
    out = jnp.zeros((bases.shape[0], 128), jnp.int32)
    out = out.at[:, dspark.OUT_COUNT].set(count).at[:, dspark.OUT_BONUS].set(anchor)
    # Outputs that depend on each request's own operands.
    out = out.at[:, 40].set(aux[0, :: logits.shape[1], 0].astype(jnp.int32))
    out = out.at[:, 41].set(logits[:, 0, 0].astype(jnp.int32))
    out = out.at[:, 42].set(tables[:, 0]).at[:, 43].set(previous[:, 0])
    rows = aux[0, :, :1].astype(jnp.float32)
    return out, jnp.stack([rows, rows + 1])  # [layers, rows, 1] context latents


def _stub_commit(pools, latents, tables, positions):
    return tuple(
        pool.at[positions].set(latents[layer, :, 0]) for layer, pool in enumerate(pools)
    )


@pytest.mark.parametrize("verified,dp", [(16, 1), (16, 2), (32, 2)])
def test_mla_drafting_in_parts_matches_one_call(verified, dp):
    rng = np.random.default_rng(verified + dp)
    rows_per, pages = 4, 3
    control = Control(slots=65, rows=64, pages=pages)
    slots = rng.permutation(np.arange(1, 65))[:verified]
    entries = [
        (int(s), i % 3 == 0, int(rng.integers(5, 999)), 0, (0.0, 1.0, 0, 0))
        for i, s in enumerate(slots)
    ]
    plan = control.plan(entries, [np.arange(pages, dtype=np.int32)] * verified)
    state = jnp.asarray(
        np.concatenate([rng.integers(0, 50, 3 * control.slots), plan]), jnp.int32
    )
    total = verified * rows_per
    bases = 100 * rng.permutation(verified)  # distinct positions per request
    positions = (bases[:, None] + np.arange(rows_per)[None, :]).reshape(-1)
    ids = np.concatenate(
        [
            rng.integers(0, 1000, total),
            positions,
            rng.integers(0, 1000, 2 * total),
            rng.integers(0, 1000, verified * pages),
        ]
    )
    ids = jnp.asarray(ids, jnp.int32)
    aux = jnp.asarray(rng.integers(0, 99, (5, total, 16)), jnp.bfloat16)
    logits = jnp.asarray(rng.integers(0, 99, (1, total, 32)), jnp.float32)
    decisions = jnp.asarray(
        np.stack(
            [rng.integers(0, rows_per, verified), rng.integers(0, 999, verified)], 1
        ),
        jnp.int32,
    )
    previous = jnp.asarray(rng.integers(0, 999, (verified, 128)), jnp.int32)
    pools = (jnp.zeros(100 * verified, jnp.float32),) * 2

    def draft(index, state, pools):
        fn = _mla_batched_fn(
            dspark,
            _stub_mla_fused,
            _stub_commit,
            control,
            (),
            2,
            index,
            verified,
            rows_per,
        )
        R = len(index)
        packed = (
            R > 16
        )  # one [R, 128] vector operand and result (64-argument op schemas)
        given = (
            (previous[np.asarray(index)],)
            if packed
            else (previous[j : j + 1] for j in index)
        )
        out = fn(*pools, *given, aux, logits, ids, state, decisions)
        n = 1 if packed else R
        vectors = [out[0][j : j + 1] for j in range(R)] if packed else out[:R]
        return vectors, out[n : n + 2], out[n + 2], out[n + 3]

    whole = draft(tuple(range(verified)), state, pools)
    vectors, emitted, order = [None] * verified, [], []
    part_state, part_pools = state, pools
    for index in MlaDsparkDraft.parts(verified, dp):
        # At most eight a call; under DP as many of each group's, group-major.
        assert len(index) <= 8
        assert [j // (verified // dp) for j in index] == sorted(
            [g for g in range(dp)] * (len(index) // dp)
        )
        part_vectors, part_pools, part_emitted, part_state = draft(
            index, part_state, part_pools
        )
        for j, vector in zip(index, part_vectors, strict=True):
            vectors[j] = vector
        emitted.append(part_emitted)
        order.extend(index)
    assert sorted(order) == list(range(verified))
    np.testing.assert_array_equal(np.concatenate(vectors), np.concatenate(whole[0]))
    for part_pool, whole_pool in zip(part_pools, whole[1], strict=True):
        np.testing.assert_array_equal(part_pool, whole_pool)
    np.testing.assert_array_equal(np.concatenate(emitted)[np.argsort(order)], whole[2])
    np.testing.assert_array_equal(part_state, whole[3])


@pytest.mark.parametrize(
    "verified,dp,rows_per,calls",
    [
        (8, 1, 8, 1),
        (2, 2, 8, 1),
        (4, 2, 8, 1),
        (8, 2, 8, 2),
        (16, 2, 4, 1),
        (24, 2, 4, 2),
        (32, 2, 4, 2),
    ],
)
def test_mla_draft_parts_fit_the_kernel(verified, dp, rows_per, calls):
    """A fused MLA draft call takes at most 64 rows, and under attention DP2 at most
    32 rows of 8-row sequences (B8 x 8 drafts in two calls of four requests); B24 x 4
    drafts 16 requests, then the other 8, as many of each group's."""
    parts = MlaDsparkDraft.parts(verified, dp, rows_per)
    assert len(parts) == calls
    assert all(
        len(index) * rows_per <= (32 if dp > 1 and rows_per == 8 else 64)
        for index in parts
    )
    assert sorted(j for index in parts for j in index) == list(range(verified))
    share = verified // dp
    for index in parts:
        assert [j // share for j in index] == sorted(
            list(range(dp)) * (len(index) // dp)
        )


def _config(attention_dp, schedule, max_num_seqs=32, dsa=None):
    return MegakernelEngineConfig(
        role="decode",
        tensor_parallel_size=32,
        decode_context_parallel_size=32 // attention_dp,
        block_size=512,
        kv_cache_dtype="fp8",
        max_num_seqs=max_num_seqs,
        max_model_len=1 << 17,
        max_num_batched_tokens=512,
        num_speculative_tokens=7,
        num_speculative_tokens_per_batch_size=schedule,
        attention_dp=attention_dp,
        dsa=dsa,
    )


# Group loads -> the verify a step takes.
_K31_PICKS = {(1, 0): 2, (4, 4): 8, (8, 8): 16, (9, 8): 24, (12, 5): 24, (12, 12): 24}


@pytest.mark.parametrize(
    "dsa, max_num_seqs, batches, picks",
    [
        (True, 32, (2, 4, 8, 16, 24, 32), {**_K31_PICKS, (13, 11): 32, (16, 16): 32}),
        (True, 24, (2, 4, 8, 16, 24), _K31_PICKS),
        (True, 16, (2, 4, 8, 16), {(4, 4): 8, (8, 8): 16, (9, 7): 0}),
        (
            True,
            48,
            (2, 4, 8, 16, 24, 32, 48),
            {(16, 16): 32, (17, 16): 48, (24, 24): 48},
        ),
        (False, 32, (2, 4, 8, 16, 32), {(8, 8): 16, (9, 8): 32, (12, 12): 32}),
        (False, 24, (2, 4, 8, 16, 32), {(9, 8): 32, (12, 12): 32}),
    ],
)
def test_attention_dp2_verify_batches_hold_the_fuller_group(
    dsa, max_num_seqs, batches, picks
):
    """Under attention DP2 the decoder compiles each verify size some batch needs,
    from the one holding its even split to the one holding its fuller group, and a
    step takes the smallest whose group share holds the fuller group (0: none, it
    decodes plainly): Kimi-K3.1's 24-request verify (48 rows a group) takes 17 to
    24 requests with at most 12 a group, its 48-request one (96 rows a group) 33 to
    48 with at most 24; Kimi-K3 keeps 32."""
    config = _config(
        2, ((1, max_num_seqs, 3),), max_num_seqs, object() if dsa else None
    )
    ops = types.SimpleNamespace(
        num_slots=Control.total_slots(2 * max_num_seqs + 1),
        attention_dp=2,
        rank=0,
        batch_sizes=dp_batch_sizes(decode_batch_sizes(max(32, max_num_seqs)), 2, dsa),
        dsa=object() if dsa else None,
    )
    decoder = KimiDecoder(config, ops, types.SimpleNamespace(), tp_rank=0)
    assert decoder.spec_shapes == tuple((b, 4) for b in batches)
    for (first, second), compiled in picks.items():
        groups = [0] * first + [1] * second
        assert decoder._spec_batch(first + second, 4, groups) == compiled


@pytest.mark.parametrize(
    "dsa, compiled, picks",
    [
        (
            True,
            (2, 4, 8, 16, 32, 48, 64, 80, 96, 128),
            {
                (1, 0): 2,
                (9, 8): 32,
                (16, 16): 32,
                (17, 3): 48,
                (24, 24): 48,
                (25, 24): 64,
                (33, 3): 80,
                (40, 40): 80,
                (41, 40): 96,
            },
        ),
        (False, (2, 4, 8, 16, 32, 64, 96, 128), {(12, 12): 32, (24, 24): 64}),
    ],
)
def test_attention_dp2_plain_steps_pad_to_the_fuller_group(dsa, compiled, picks):
    """A plain step under attention DP2 runs the smallest compiled batch whose
    half holds the fuller group, each group's requests on its rows of every
    local row owner (dp_group_rows): Kimi-K3.1 also compiles B48 (24 requests a
    group, 6 an owner) and B80 (40, 10); Kimi-K3 and attention DP4 keep theirs."""
    sizes = dp_batch_sizes(decode_batch_sizes(128), 2, dsa)
    assert sizes == compiled
    assert dp_batch_sizes(decode_batch_sizes(128), 4, dsa) == (32, 64, 96, 128)
    ops = types.SimpleNamespace(batch_sizes=sizes)
    ops.batch_for = lambda rows: DecodeOps.batch_for(ops, rows)
    decoder = types.SimpleNamespace(groups=2, ops=ops)
    for (first, second), want in picks.items():
        groups = [0] * first + [1] * second
        entries = [(i + 1, True, 0, 0, None) for i in range(first + second)]
        tables = [np.zeros(2, np.int32)] * len(groups)
        batch, _, _, rows = KimiDecoder._place(decoder, groups, entries, tables, 2)
        assert batch == want
        order = dp_group_rows(batch, 2).tolist()
        assert rows == order[:first] + order[batch // 2 : batch // 2 + second]


@pytest.mark.parametrize("rows", [4, 8, 16, 32, 48, 64, 96, 128, 192, 256])
@pytest.mark.parametrize("axis", [0, 1])
def test_from_dp_group_rows_matches_the_row_gather(rows, axis):
    value = np.arange(5 * rows * 3, dtype=np.float32).reshape(5, rows, 3)
    value = np.moveaxis(value, 1, axis)
    expected = np.take(value, dp_group_rows(rows, 2), axis=axis)
    np.testing.assert_array_equal(
        np.asarray(from_dp_group_rows(jnp.asarray(value), 2, axis=axis)), expected
    )


def test_attention_dp2_speculates_up_to_32_requests():
    schedule = ((1, 2, 7), (3, 32, 3))
    dense = spec_tokens_per_batch(_config(2, schedule))
    assert dense[1:3] == (7, 7) and set(dense[3:]) == {3}
    with pytest.raises(NotImplementedError):
        spec_tokens_per_batch(_config(1, schedule))
    with pytest.raises(NotImplementedError):
        spec_tokens_per_batch(_config(2, ((1, 16, 7),)))


@pytest.mark.parametrize(
    "requests, rows_per", [(2, 8), (16, 4), (24, 4), (32, 4), (64, 4)]
)
def test_enter_one_pass_ids_match_the_request_loop(monkeypatch, requests, rows_per):
    """KernelConfig.dspark_enter_one_pass_shapes builds the batched verify's ids
    with one op per field; they are the per-request loop's."""
    from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
    from vllm_torchtpu.megakernel.kimi_k3 import decode

    monkeypatch.setattr(
        decode, "register_global_op", lambda name, mesh, fn, *a, **k: fn
    )
    rng = np.random.default_rng(requests)
    slots, pages = 48, 6
    layout = Control(slots, requests, pages)
    layout.key = lambda: "test"
    control = rng.integers(0, 1000, layout.size).astype(np.int32)
    plan = control[layout.plan_start : layout.tables_start].reshape(requests, 8)
    plan[:, Control.SLOT] = rng.integers(0, slots, requests)
    plan[:, Control.RESET] = rng.integers(0, 2, requests)
    control[2 * slots : 3 * slots] = rng.integers(0, Control.BANK + 1, slots)
    vectors = [
        jnp.asarray(rng.integers(-5, 1 << 20, (1, 128)), jnp.int32)
        for _ in range(requests)
    ]
    modes = jnp.asarray(rng.integers(0, 2, requests), jnp.int32)
    owner = types.SimpleNamespace(
        layout=layout,
        ops=types.SimpleNamespace(mesh=None, cached_op=lambda key, build: build()),
    )
    owner._pack_vectors = lambda count: KimiDecoder._pack_vectors(owner, count)
    ids = []
    for shapes in (((requests, rows_per),), ()):
        settings = kernel_config.active().replace(
            attention_dp=2,
            dspark_enter_one_pass_shapes=shapes,
            dspark_enter_kernel_shapes=(),
        )
        monkeypatch.setattr(kernel_config, "active", lambda s=settings: s)
        fn = KimiDecoder._enter_batched(owner, requests, rows_per)
        ids.append(np.asarray(fn(jnp.asarray(control), *vectors, modes)[0]))
        # The last DP2 draft call's vectors as one operand (DsparkDraft.batch_vectors).
        fn = KimiDecoder._enter_batched(owner, requests, rows_per, stacked=True)
        stacked = jnp.stack(vectors, axis=1)
        ids.append(np.asarray(fn(jnp.asarray(control), stacked, modes)[0]))
    for other in ids[1:]:
        np.testing.assert_array_equal(other, ids[0])


@pytest.mark.parametrize("requests, rows_per", [(2, 8), (4, 4), (32, 4), (64, 4)])
def test_enter_packet_matches_the_verify_metadata_op(monkeypatch, requests, rows_per):
    """KernelConfig.dspark_enter_packet_shapes: the enter op's packet is the one
    DecodeOps._build_verify_metadata builds from its ids, and its ids are the
    packet-less op's."""
    from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
    from vllm_torchtpu.megakernel.kimi_k3 import decode, decode_ops

    def unwrapped(name, mesh, fn, *a, **k):
        return fn

    monkeypatch.setattr(decode, "register_global_op", unwrapped)
    monkeypatch.setattr(decode_ops, "register_op", unwrapped)
    rng = np.random.default_rng(requests + rows_per)
    slots, pages = 48, 6
    layout = Control(slots, requests, pages)
    layout.key = lambda: "test"
    control = rng.integers(0, 1000, layout.size).astype(np.int32)
    plan = control[layout.plan_start : layout.tables_start].reshape(requests, 8)
    plan[:, Control.SLOT] = rng.integers(0, slots, requests)
    control = jnp.asarray(control)
    vectors = [
        jnp.asarray(rng.integers(-5, 1 << 20, (1, 128)), jnp.int32)
        for _ in range(requests)
    ]
    modes = jnp.asarray(rng.integers(0, 2, requests), jnp.int32)
    owner = types.SimpleNamespace(
        layout=layout,
        ops=types.SimpleNamespace(mesh=None, cached_op=lambda key, build: build()),
    )
    owner._pack_vectors = lambda count: KimiDecoder._pack_vectors(owner, count)
    outputs = []
    for shapes in (((requests, rows_per),), ()):
        settings = kernel_config.active().replace(
            attention_dp=2,
            dspark_enter_one_pass_shapes=((requests, rows_per),),
            dspark_enter_packet_shapes=shapes,
            dspark_enter_kernel_shapes=(),
        )
        monkeypatch.setattr(kernel_config, "active", lambda s=settings: s)
        assert decode.enter_packet(requests, rows_per) == bool(shapes)
        fn = KimiDecoder._enter_batched(owner, requests, rows_per)
        outputs.append(fn(control, *vectors, modes))
    (ids, packet), (reference,) = outputs
    np.testing.assert_array_equal(np.asarray(ids), np.asarray(reference))
    metadata = types.SimpleNamespace(_ops={}, mesh=None)
    body = DecodeOps._build_verify_metadata(metadata, layout, requests)
    (expected,) = body(reference, control, modes)
    np.testing.assert_array_equal(np.asarray(packet), np.asarray(expected))


@pytest.mark.parametrize(
    "requests, rows_per", [(2, 8), (4, 4), (32, 4), (48, 4), (64, 4)]
)
def test_enter_kernel_matches_the_one_pass_ops(monkeypatch, requests, rows_per):
    """KernelConfig.dspark_enter_kernel_shapes: dspark_dp2.make_enter_operand
    (Pallas TPU interpret mode) returns the one-pass XLA ops' ids and packet, with
    resets, accepted entries above the bank, and slots that are negative or past
    the control (jnp indexing's wrap and clamp)."""
    from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config
    from vllm_torchtpu.megakernel.kimi_k3 import decode

    monkeypatch.setattr(
        decode, "register_global_op", lambda name, mesh, fn, *a, **k: fn
    )
    rng = np.random.default_rng(requests * 10 + rows_per)
    slots, pages = 48, 6
    layout = Control(slots, requests + 3, pages)
    layout.key = lambda: "test"
    control = rng.integers(-1000, 1000, layout.size).astype(np.int32)
    plan = control[layout.plan_start : layout.tables_start].reshape(-1, 8)
    plan[:, Control.SLOT] = rng.integers(0, slots, len(plan))
    plan[:, Control.RESET] = rng.integers(0, 2, len(plan))
    plan[0, Control.SLOT], plan[0, Control.RESET] = -5, 0
    plan[1, Control.SLOT], plan[1, Control.RESET] = layout.size + 9, 0
    control[2 * slots : 3 * slots] = rng.integers(-2, Control.BANK + 3, slots)
    control = jnp.asarray(control)
    stacked = jnp.asarray(rng.integers(-5, 1 << 20, (1, requests, 128)), jnp.int32)
    modes = jnp.asarray(rng.integers(0, 2, requests), jnp.int32)
    owner = types.SimpleNamespace(
        layout=layout,
        ops=types.SimpleNamespace(
            mesh=Mesh(np.asarray(jax.devices()[:1]), ("tp",)),
            cached_op=lambda key, build: build(),
        ),
    )
    outputs = []
    for kernels in (((requests, rows_per),), ()):
        settings = kernel_config.active().replace(
            attention_dp=2,
            dspark_enter_one_pass_shapes=((requests, rows_per),),
            dspark_enter_kernel_shapes=kernels,
        )
        monkeypatch.setattr(kernel_config, "active", lambda s=settings: s)
        with pltpu.force_tpu_interpret_mode():
            fn = KimiDecoder._enter_batched(owner, requests, rows_per, stacked=True)
            outputs.append(fn(control, stacked, modes))
    for have, want in zip(*outputs, strict=True):
        np.testing.assert_array_equal(np.asarray(have), np.asarray(want))


def test_row_take_matches_the_row_map_gather(monkeypatch):
    """KernelConfig.verify_row_take_shapes: _row_map's one op puts emitted row
    ``rows[i]`` at row ``i`` and a -1 row at every index of the blank row, as the
    concatenate and index_select do."""
    from vllm_torchtpu.megakernel.kimi_k3 import decode

    monkeypatch.setattr(
        decode, "register_global_op", lambda name, mesh, fn, *a, **k: fn
    )
    owner = types.SimpleNamespace(
        WIDTH=KimiDecoder.WIDTH,
        ops=types.SimpleNamespace(mesh=None, cached_op=lambda key, build: build()),
    )
    rng = np.random.default_rng(7)
    emitted = rng.integers(-1, 1000, (32, KimiDecoder.WIDTH)).astype(np.int32)
    index = np.full(40, 32, np.int32)
    index[:30] = rng.permutation(32)[:30]
    index[3] = 32
    (got,) = KimiDecoder._row_take(owner, 32)(jnp.asarray(emitted), jnp.asarray(index))
    padded = np.concatenate((emitted, np.full((1, KimiDecoder.WIDTH), -1, np.int32)))
    np.testing.assert_array_equal(np.asarray(got), padded[index])


def _stub_dp2_draft(monkeypatch, shapes, calls, chained=()):
    """A DsparkDraft whose DP2 ops are torch stand-ins, recording each op's kind;
    at ``chained`` shapes the draft op takes the modes and returns the next
    operand (``("ids", step)``, ``("packet", step)``)."""
    import torch

    from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config

    settings = kernel_config.active().replace(
        draft_stacked_ring_shapes=shapes,
        draft_chained_enter_shapes=chained,
        draft_row_take_shapes=(),
    )
    monkeypatch.setattr(kernel_config, "active", lambda: settings)
    monkeypatch.setattr(
        "torch_tpu._internal.sync.synchronize", lambda *a, **k: None, raising=False
    )

    def op(
        kind,
        requests,
        control=None,
        rows_per=0,
        null_period=None,
        runner_rows=0,
        carry_bank=None,
        program=False,
    ):
        def run(*args):
            calls.append(kind)
            if kind.startswith("stack_"):
                return (torch.stack(args, dim=1),)
            if kind.startswith("unstack_"):
                return tuple(args[0][:, j] for j in range(requests))
            caches, positions, vectors = args[:3]
            step = args[3]  # the stand-in's aux: this step's increment
            out = (vectors + step, caches * 2 + step, positions + step, None, args[6])
            if (requests, rows_per) in chained:
                out += (("ids", step), ("packet", step))
            return out

        return run

    draft = object.__new__(DsparkDraft)
    draft.weights, draft.names, draft.dp2 = {}, (), object()
    draft._dp2_op = op
    draft._next_operand = None
    return draft


def test_dp2_draft_chained_operand_takes_the_same_inputs(monkeypatch):
    """KernelConfig.draft_chained_enter_shapes: the next operand of a DP2 draft
    call stands in only for an enter of its control, stacked vectors and modes,
    once."""
    import torch

    from vllm_torchtpu.megakernel.kimi_k3.draft import DraftState

    shapes = ((2, 4),)  # not a control-kernel shape: no next operand
    draft = _stub_dp2_draft(monkeypatch, shapes, [], chained=shapes)
    states = [
        DraftState(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 128))
        for _ in range(2)
    ]
    draft._step_dp2(states, 1, None, None, None, None, None, 4, False)
    assert draft._next_operand is None
    shapes = ((2, 8),)
    draft = _stub_dp2_draft(monkeypatch, shapes, [], chained=shapes)
    states = [
        DraftState(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 128))
        for _ in range(2)
    ]
    modes, other = torch.ones(2), torch.ones(2)
    for step in (1, 2):
        control = torch.full((3,), step)
        states, _, out = draft._step_dp2(
            states, step, None, None, control, None, None, 8, False, modes=modes
        )
        assert out is control
        vectors = draft.batch_vectors(states, 8)
        assert vectors is not None
        assert draft._next_operand is not None
        if step == 1:
            assert draft.chained_operand(out, vectors, other) is None
            assert draft.chained_operand(out, vectors, modes) is None  # taken
            continue
        assert draft.chained_operand(torch.full((3,), step), vectors, modes) is None
    states, _, out = draft._step_dp2(
        states, 3, None, None, control, None, None, 8, False, modes=modes
    )
    vectors = draft.batch_vectors(states, 8)
    assert draft.chained_operand(out, vectors, modes) == (("ids", 3), ("packet", 3))
    with pytest.raises(ValueError, match="modes"):
        draft._step_dp2(states, 4, None, None, control, None, None, 8, False)


@pytest.mark.parametrize("requests, rows_per", [(2, 8), (32, 4), (64, 4)])
def test_dp2_draft_stacked_rings_match_per_request_states(
    monkeypatch, requests, rows_per
):
    """KernelConfig.draft_stacked_ring_shapes: consecutive DP2 drafts of the same
    requests in the same rows pass the stacked rings on, and every request's ring,
    positions and vector equal the per-request states' (a new request in row 0
    on the last step: split and stacked again)."""
    import torch

    from vllm_torchtpu.megakernel.kimi_k3.draft import DraftState

    def initial():
        return [
            DraftState(
                torch.full((1, 2, 3), float(j)),
                torch.full((1, 4), j, dtype=torch.int32),
                torch.full((1, 128), -j, dtype=torch.int32),
            )
            for j in range(requests)
        ]

    results, counts = [], []
    for shapes in (((requests, rows_per),), ()):
        calls = []
        draft = _stub_dp2_draft(monkeypatch, shapes, calls)
        states = initial()
        for step in range(1, 5):
            if step == 4:  # a request joins
                states[0] = initial()[0]
            # The verify operand takes the stacked vectors exactly when the draft does.
            stacked = draft.batch_vectors(states, rows_per)
            assert (stacked is not None) == (bool(shapes) and step in (2, 3))
            states, _, _ = draft._step_dp2(
                states, step, None, None, None, None, None, rows_per, False
            )
        states = [draft._own_ring(s) for s in states]
        results.append([(s.cache, s.positions, s.vector) for s in states])
        counts.append({kind: calls.count(kind) for kind in set(calls)})
    for kept, reference in zip(*results, strict=True):
        for a, b in zip(kept, reference, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert counts[1]["stack_cache"] == counts[1]["unstack_cache"] == 4
    # Steps 1 and 4 stack (cold states; a new one), step 4 and the end split.
    assert counts[0]["stack_cache"] == counts[0]["unstack_cache"] == 2
    assert counts[0]["stack_vector"] == counts[0]["unstack_vector"] == 2
    assert counts[0]["draft"] == 4


def test_padding_states_keep_the_dp2_stacked_rings_in_order(monkeypatch):
    """KimiDecoder._pad_states: padding groups take back the states of the rows
    they padded, so consecutive DP2 drafts of a verify with padding rows pass
    the stacked rings on (stacked once, never split)."""
    import dataclasses

    import torch

    from vllm_torchtpu.megakernel.kimi_k3.draft import DraftState

    requests, live = 8, (0, 1, 4, 5)
    calls = []
    draft = _stub_dp2_draft(monkeypatch, ((requests, 4),), calls)
    draft.new_state = lambda anchor: DraftState(
        torch.zeros(1, 2, 3),
        torch.zeros(1, 4, dtype=torch.int32),
        torch.zeros(1, 128, dtype=torch.int32),
    )
    owner = types.SimpleNamespace(draft=draft, _pads=[], _zero=None)
    held = {row: draft.new_state(None) for row in live}
    for step in range(1, 5):
        states = [held.get(row) for row in range(requests)]
        padding = [row for row in range(requests) if row not in held]
        for row, state in zip(
            padding, KimiDecoder._pad_states(owner, len(padding)), strict=True
        ):
            states[row] = state
        states, _, _ = draft._step_dp2(
            states, step, None, None, None, None, None, 4, False
        )
        held = {row: states[row] for row in live}
        owner._pads.extend(
            dataclasses.replace(states[row], layout=None) for row in padding
        )
    assert calls.count("draft") == 4 and calls.count("stack_cache") == 1
    assert "unstack_cache" not in calls


def test_dp2_draft_state_of_a_taken_stack_is_refused(monkeypatch):
    import torch

    from vllm_torchtpu.megakernel.kimi_k3.draft import DraftState

    draft = _stub_dp2_draft(monkeypatch, ((2, 8),), [])
    states = [
        DraftState(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 128))
        for _ in range(2)
    ]
    first, _, _ = draft._step_dp2(states, 1, None, None, None, None, None, 8, False)
    draft._step_dp2(first, 1, None, None, None, None, None, 8, False)
    with pytest.raises(RuntimeError, match="later draft call took"):
        draft._own_ring(first[0])
    second, _, _ = draft._step_dp2(states, 1, None, None, None, None, None, 8, False)
    draft._own_ring(second[0])
    with pytest.raises(RuntimeError, match="another state took"):
        draft._own_ring(second[0])


@pytest.mark.parametrize("kind", [DsparkDraft, MlaDsparkDraft])
def test_both_drafts_take_the_decoders_compilation_call(kind):
    """The decoder's precompile passes its draft keywords to either draft class
    (``draft_class`` picks it by checkpoint), so neither rejects one at init."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(KimiDecoder)))
    (call,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "compilation_calls"
        and ast.unparse(node.func.value) == "self.draft"
    ]
    keywords = {keyword.arg: None for keyword in call.keywords}
    assert {"state_bank", "post_states"} <= set(keywords)
    inspect.signature(kind.compilation_calls).bind(None, None, False, (), **keywords)


def test_chained_verifies_read_the_last_post_states_or_commit_them(monkeypatch):
    """KernelConfig.kda_post_state_chain_shapes: a DP2 verify whose shape and
    plan-row slots are the last chained verify's takes its rows (no commit)
    with both post-state buffers; any other verify, a read of the banks or
    another op first commits them (DecodeOps.settle_states, the convolution
    and recurrent states of the last verify), and banks cannot be replaced
    over them."""
    from vllm_torchtpu.megakernel.kimi_k3 import decode_ops

    events = []
    ops = decode_ops.DecodeOps.__new__(decode_ops.DecodeOps)
    ops.attention_dp, ops._ops, ops._shared = 2, {}, {}
    ops.names, ops.weights = (), {}
    ops.unified_pools, ops.index_cache = [], None
    ops.slots = ["conv", "bank"]
    ops.post_states, ops._stacked = "post", ("norms",)
    ops.conv_post_states = "conv_post"
    ops._unchained_rows = lambda requests: "unchained"
    ops._build_verify_batched = lambda *args: "op"

    def settle(requests, rows_per):
        def run(conv, bank, conv_posts, posts, rows):
            events.append(("settle", conv_posts, posts, rows))
            return conv, bank

        return run

    ops._build_settle = settle
    steps = iter(range(1, 10))

    def run(op, rows, *operands):
        step = next(steps)
        # (stacked norms, banks, post-state buffers, rows, packet)
        events.append(("verify", operands[4], operands[-2]))
        return (
            "logits",
            "aux",
            "decisions",
            "conv",
            "bank",
            f"post{step}",
            f"conv{step}",
            f"rows{step}",
        )

    ops._run = run

    def verify(row_slots, requests=24):
        _, _, _, accepted = ops.verify_batched(
            None,
            (),
            requests,
            4,
            None,
            None,
            None,
            defer_states=True,
            packet="packet",
            row_slots=row_slots,
        )
        assert accepted is None

    held, moved = (1, 2, 0, 3), (1, 3, 0, 2)
    verify(held)
    verify(held)
    verify(held)
    verify(moved)
    assert ops.slots == ["conv", "bank"]  # a read of the banks commits them
    verify(moved)
    verify(moved, requests=16)
    ops._operands()
    assert events == [
        ("verify", "conv_post", "unchained"),
        ("verify", "conv1", "rows1"),
        ("verify", "conv2", "rows2"),
        ("settle", "conv3", "post3", "rows3"),
        ("verify", "conv3", "unchained"),
        ("settle", "conv4", "post4", "rows4"),
        ("verify", "conv4", "unchained"),
        ("settle", "conv5", "post5", "rows5"),
        ("verify", "conv5", "unchained"),
        ("settle", "conv6", "post6", "rows6"),
    ]
    verify(moved)
    with pytest.raises(RuntimeError, match="pending chain"):
        ops.slots = ["conv", "other"]


def test_following_draft_takes_the_draft_ops_operands(monkeypatch):
    """DsparkDraft.following_dp2: given the verify's aux rows, logits and
    decisions, its function calls the draft op's program on exactly the operands
    _step_dp2 passes the draft op, and its specs and donations are the op's
    without those three."""
    import torch
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.decode_ops import ShardedProgram
    from vllm_torchtpu.megakernel.kimi_k3.draft import DraftState

    shape = (2, 8)
    received = []
    draft = _stub_dp2_draft(monkeypatch, (shape,), [], chained=(shape,))
    stub = draft._dp2_op
    draft.names = ("w0", "w1")
    draft.weights = {"w0": "W0", "w1": "W1"}
    specs = tuple(P(str(i)) for i in range(12))

    def op(kind, *args, program=False):
        run = stub(kind, *args)
        if kind != "draft":
            return run

        def recorded(*operands):
            received.append(operands)
            return run(*operands[2:])

        if program:
            return ShardedProgram("pallas::k3_draft", recorded, specs, (), (2,), "key")
        return recorded

    draft._dp2_op = op
    modes = torch.ones(2)

    def states():
        return [
            DraftState(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 128))
            for _ in range(2)
        ]

    draft._step_dp2(
        states(),
        1,
        "logits",
        "ids",
        "control",
        "decisions",
        None,
        8,
        False,
        modes=modes,
    )
    call = draft.following_dp2(states(), "ids", "control", None, 8, modes=modes)
    call.finish(call.fn(1, "logits", "decisions", *call.operands))
    expected, got = received
    assert len(expected) == len(got) == 11
    for a, b in zip(expected, got, strict=True):
        assert a is b or torch.equal(a, b)
    # Without the aux rows, logits and decisions (operands 5, 6 and 9).
    assert call.in_specs == specs[:5] + specs[7:9] + specs[10:]
    assert call.donated == (2,) and call.name == "k3_draft"
    assert len(call.operands) == 8


def test_chained_verify_runs_the_following_call_in_its_op(monkeypatch):
    """DecodeOps.verify_batched's ``then``: one op takes the verify's operands
    and the call's, runs the call on the verify's logits, aux rows and
    decisions, keeps the verify's chain and returns the call's finish of its
    own outputs; a verify that is not chained refuses it."""
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3 import decode_ops

    monkeypatch.setattr(decode_ops.jax, "shard_map", lambda body, **_: body)
    monkeypatch.setattr(
        decode_ops,
        "register_grouped_global_op",
        lambda name, mesh, fn, *a, **k: fn,
    )
    ops = decode_ops.DecodeOps.__new__(decode_ops.DecodeOps)
    ops.attention_dp, ops._ops, ops._shared = 2, {}, {}
    ops.names, ops.weights, ops.mesh = (), {}, None
    ops.unified_pools, ops.index_cache = [], None
    ops.slots = ["conv", "bank"]
    ops.post_states, ops._stacked = "post", ("norms",)
    ops.conv_post_states = "conv_post"
    ops._unchained_rows = lambda requests: "unchained"

    def verify_body(*operands):
        assert operands[-1] == "packet"
        return ("logits", "aux", "decisions", "conv", "bank", "post", "conv1", "rows")

    verify_program = decode_ops.ShardedProgram(
        "pallas::k3_verify", verify_body, (P(),) * 7, (P(),) * 8, (1,), "verify"
    )
    ops._build_verify_batched = lambda *args, program=False: (
        verify_program if program else "op"
    )
    returned = []

    def run(op, rows, *operands):
        returned.append(op(*operands))
        return returned[-1]

    ops._run = run
    then = decode_ops.FollowingCall(
        "draft",
        "k3_draft",
        lambda aux, logits, decisions, *operands: (
            (aux, logits, decisions) + operands,
        ),
        ("x", "y"),
        (P(), P()),
        (P(),),
        (1,),
        lambda outputs: ("finished", outputs),
    )

    def verify(requests):
        return ops.verify_batched(
            None,
            (),
            requests,
            4,
            None,
            None,
            None,
            defer_states=True,
            packet="packet",
            row_slots=(1, 2),
            then=then,
        )

    assert verify(24) == ("finished", (("aux", "logits", "decisions", "x", "y"),))
    # The op does not return the logits, aux rows and decisions it consumed.
    assert returned[-1][:5] == ("conv", "bank", "post", "conv1", "rows")
    assert ops._chain == ((24, 4), (1, 2), "rows")
    assert ops.post_states == "post" and ops.conv_post_states == "conv1"
    monkeypatch.setattr(ops, "chains_states", lambda *shape: False)
    with pytest.raises(ValueError, match="only chained"):
        verify(24)
