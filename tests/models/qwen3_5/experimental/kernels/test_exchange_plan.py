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
"""The plan kernel of the capacity exchange against the XLA ops it replaces:
the fit check, sizes, offsets, send index and receive rows, for every rank."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen3_5.experimental.kernels.exchange_plan import (
    exchange_plan,
    exchange_plan_supported,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import ragged_a2a_core as ram

TOPK = 10


@pytest.fixture(autouse=True)
def _drop_compiled_programs():
    """Each interpreted plan kernel compiles to a host program that holds
    memory maps of its own; dropping a test's programs after it keeps the
    process under the host's limit on maps (vm.max_map_count)."""
    yield
    jax.clear_caches()


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")


def reference(words, ep_rank, *, tp_size, slots_per_rank, rows, routes):
    """The capacity exchange's XLA ops (`_capacity_overflow` and the planned
    branch of `_capacity_exchange` with the row scatter) on the gathered words
    [D, K, S]."""
    num_members, _, num_tokens = words.shape
    ids = jnp.swapaxes(words, 1, 2) >> 16
    over = ram._capacity_overflow(
        ids,
        tp_size=tp_size,
        local_num_experts=slots_per_rank,
        rows=rows,
        routes=routes,
    )
    dp_pos = ep_rank // tp_size
    member_index = functools.partial(
        ram._member_index,
        ep_rank=ep_rank,
        dp_size=num_members,
        tp_size=tp_size,
        local_num_experts=slots_per_rank,
    )
    member = jnp.arange(num_members, dtype=jnp.int32)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    fits = jnp.logical_not(over)
    need_any = (member_index(ids[dp_pos])[:, :, None] == member).any(axis=1)
    need = (member_index(ids)[..., None] == member).any(axis=2) & fits
    need_in = (need & (member == dp_pos)).any(axis=2)
    counts = need.sum(axis=1, dtype=jnp.int32)
    send_sizes = (need_any & fits).sum(axis=0, dtype=jnp.int32)
    recv_sizes = need_in.sum(axis=1, dtype=jnp.int32)
    recv_start = ram._exclusive_cumsum(recv_sizes, 0)
    earlier = (member < dp_pos).astype(jnp.int32)
    out_row = (
        ram._exclusive_cumsum(need_any.sum(axis=0, dtype=jnp.int32), 0)
        + jnp.cumsum(need_any, axis=0, dtype=jnp.int32)
        - 1
    )
    out_row = jnp.where(need_any, out_row, rows)
    row = jnp.arange(rows, dtype=jnp.int32)
    return dict(
        overflow=over,
        send_start=ram._exclusive_cumsum(send_sizes, 0),
        send_sizes=send_sizes,
        send_landing=(counts * earlier[:, None]).sum(axis=0),
        recv_sizes=recv_sizes,
        need_in=need_in,
        in_row=recv_start[:, None] + jnp.cumsum(need_in, axis=1, dtype=jnp.int32) - 1,
        send_index=jnp.where(out_row[:, :, None] == row, token[:, None, None], 0).sum(
            axis=(0, 1)
        ),
        count=jnp.max(jnp.where(out_row < rows, out_row + 1, 0), initial=0),
        src_rows=recv_sizes.sum(),
    )


def gathered_words(rng, num_members, tp_size, num_tokens, slots_per_rank, *, routing):
    """Packed routing [D, K, S] as the routing all-gather delivers it:
    ``uniform``, ``skewed`` (most routes on the first members), ``hot_rank``
    (as many routes as fit on one rank), ``padded`` (uniform with a sixth of
    the tokens unrouted) or ``unrouted``."""
    ranks = num_members * tp_size
    slots = ranks * slots_per_rank
    if routing in ("uniform", "padded", "unrouted"):
        ids = np.stack(
            [rng.permutation(slots)[:TOPK] for _ in range(num_members * num_tokens)]
        )
    elif routing == "skewed":
        weights = np.exp(-np.arange(slots) / (slots / 6))
        ids = np.stack([
            rng.choice(slots, TOPK, replace=False, p=weights / weights.sum())
            for _ in range(num_members * num_tokens)
        ])  # fmt: skip
    elif routing == "hot_rank":
        hot = min(TOPK, slots_per_rank)
        ids = np.stack([
            np.r_[rng.permutation(slots_per_rank)[:hot],
                  rng.permutation(np.arange(slots_per_rank, slots))[:TOPK - hot]]
            for _ in range(num_members * num_tokens)
        ])  # fmt: skip
    else:
        raise ValueError(routing)
    ids = ids.reshape(num_members, num_tokens, TOPK)
    if routing == "padded":
        ids[:, -max(1, num_tokens // 6) :] = -1
    if routing == "unrouted":
        ids[:] = -1
    words = (ids.astype(np.int64) << 16) | rng.integers(0, 1 << 16, ids.shape)
    return np.swapaxes(words, 1, 2).astype(np.int32)


def check(plan, want):
    count = int(want["count"])
    for name in ("send_start", "send_sizes", "send_landing", "recv_sizes"):
        np.testing.assert_array_equal(
            np.asarray(getattr(plan, name)), np.asarray(want[name]), name
        )
    assert bool(plan.overflow) == bool(want["overflow"])
    assert int(plan.count[0]) == count
    assert int(plan.src_rows[0]) == int(want["src_rows"])
    np.testing.assert_array_equal(
        np.asarray(plan.send_index)[:count], np.asarray(want["send_index"])[:count]
    )
    need_in = np.asarray(want["need_in"])
    np.testing.assert_array_equal(
        np.where(need_in, np.asarray(plan.in_row), 0),
        np.where(need_in, np.asarray(want["in_row"]), 0),
    )  # fmt: skip


def _capacity(num_members, tp_size, num_tokens, slots_per_rank, factor):
    return ram.exchange_capacity(
        dp_size=num_members,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=TOPK,
        local_num_experts=slots_per_rank,
        factor=factor,
        onehot_moe_permute_threshold=1 << 30,
        use_sparse_core=True,
        row_tile=32,
    )


# (members, TP size, slots per rank): the exchanges of 8 and 16 members with
# 16 and 8 slots per rank, 24 slots per rank (a divisor that is not a power of
# two), a TP size that is not a power of two, members padded to 16 sublanes
# whose padded rows would wrap onto live ranks of the reach word (9 x 3: ranks
# 32 to 47 onto 0 to 15), and the one-host test layouts.
LAYOUTS = [
    (8, 4, 16),
    (16, 4, 8),
    (4, 4, 24),
    (8, 3, 16),
    (9, 3, 16),
    (2, 4, 8),
    (4, 2, 8),
    (8, 1, 8),
]
TOKENS = [4, 8, 26, 104, 128]


# (routing, factor) pairs: capacity sizes from fitting to overflowing.
CASES = [
    ("uniform", 2.0),
    ("padded", 1.15),
    ("skewed", 1.0),
    ("hot_rank", 4.0),
    ("unrouted", 2.0),
    ("uniform", 0.3),
]


def _run(layout, num_tokens, ranks, interpret):
    num_members, tp_size, slots_per_rank = layout
    rng = np.random.default_rng(num_members * 1000 + num_tokens * 10 + tp_size)
    for routing, factor in CASES:
        rows, routes = _capacity(
            num_members, tp_size, num_tokens, slots_per_rank, factor
        )
        if rows >= num_members * num_tokens:
            # The full-size exchange only: no capacity plan.
            rows = max(32, (num_members * num_tokens) // 2 // 32 * 32)
            routes = max(128, rows)
        words = gathered_words(
            rng, num_members, tp_size, num_tokens, slots_per_rank, routing=routing
        )
        common = dict(
            tp_size=tp_size, slots_per_rank=slots_per_rank, rows=rows, routes=routes
        )
        for ep in ranks(num_members * tp_size, rng):
            plan = exchange_plan(
                jnp.asarray(words),
                jnp.array([ep], jnp.int32),
                interpret=interpret,
                **common,
            )
            check(plan, reference(jnp.asarray(words), ep, **common))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("num_tokens", TOKENS)
def test_plan_kernel_matches_the_xla_plan(layout, num_tokens):
    """Interpret mode: the kernel's plan equals the XLA ops' for fitting and
    overflowing steps, padded and unrouted tokens, at three ranks."""

    def ranks(n, rng):
        return sorted({0, n - 1, int(rng.integers(n))})

    _run(layout, num_tokens, ranks, interpret=True)


def test_plan_kernel_matches_the_xla_plan_on_every_rank():
    """Interpret mode, the 8-member layout at 26 tokens: every EP rank."""
    _run((8, 4, 16), 26, lambda n, rng: range(n), interpret=True)


@pytest.mark.parametrize("num_tokens", [26, 128])
def test_plan_kernel_sums_route_counters_up_to_the_byte_bound(num_tokens):
    """Interpret mode, 25 members at top-10: a hot rank's route counters sum
    to 250 per byte over the members (padded member rows add nothing)."""
    _run((25, 1, 16), num_tokens, lambda n, rng: [0, n - 1], interpret=True)


# Hot ranks: rank 0's route counter is nibble 0 of its counter word (the even
# nibbles, the even bytes' mask, the low field of the lane sums), rank 23's
# nibble 7 (the odd nibbles, the odd bytes' mask, the high field).
HOT_RANKS = [0, 23]


@pytest.mark.parametrize("hot", HOT_RANKS)
@pytest.mark.parametrize("num_tokens", [26, 128])
def test_plan_kernel_reads_whole_byte_sums_at_the_route_bound(num_tokens, hot):
    """Interpret mode: a route bound of exactly the hot rank's routes fits;
    one route below it overflows."""
    _byte_bound_case(num_tokens, hot, sorted({0, hot, 24}), interpret=True)


def _byte_bound_case(num_tokens, hot, ranks, interpret):
    # 25 members at top-10, every route on rank ``hot``: its counter bytes sum
    # to 250 per token over the members, 250 * S routes over the tokens, from
    # 25 * S rows (every token slot).
    num_members, tp_size, slots_per_rank = 25, 1, 16
    rng = np.random.default_rng(11)
    words = gathered_words(
        rng, num_members, tp_size, num_tokens, slots_per_rank, routing="hot_rank"
    )
    words = words + ((hot * slots_per_rank) << 16)
    assert ((words >> 16) // slots_per_rank == hot).all()
    hot_routes = num_members * TOPK * num_tokens
    for routes in (hot_routes, hot_routes - 1):
        common = dict(
            tp_size=tp_size,
            slots_per_rank=slots_per_rank,
            rows=num_members * num_tokens,
            routes=routes,
        )
        for ep in ranks:
            plan = exchange_plan(
                jnp.asarray(words),
                jnp.array([ep], jnp.int32),
                interpret=interpret,
                **common,
            )
            check(plan, reference(jnp.asarray(words), ep, **common))
            assert bool(plan.overflow) == (routes < hot_routes)


def test_plan_kernel_counts_received_rows_when_routes_exceed_the_rows():
    """Interpret mode: some rank's routes exceed the rows but its rows fit,
    so the exact received-row count decides (no fallback); one row fewer
    does not fit. The rank is the first of 32 and the last of 64."""
    _received_rows_case(interpret=True)


def _received_rows_case(interpret):
    # (members, TP size, slots per rank, hot rank): rank 0 of 32 ranks, and
    # the last of 64 ranks (the second reach word, the high half of its last
    # field).
    for num_members, tp_size, slots_per_rank, hot in [(8, 4, 16, 0), (16, 4, 8, 63)]:
        rng = np.random.default_rng(7)
        # Every token sends two routes to the hot rank: it sees twice its rows.
        words = gathered_words(
            rng, num_members, tp_size, 26, slots_per_rank, routing="uniform"
        )
        ids = (np.swapaxes(words, 1, 2) >> 16).copy()
        first = hot * slots_per_rank
        ids[:, :, 0], ids[:, :, 1] = first, first + 1
        for k in range(2, TOPK):
            taken = (ids[:, :, k] == first) | (ids[:, :, k] == first + 1)
            ids[:, :, k] = np.where(taken, ids[:, :, k] + 2, ids[:, :, k])
        words = np.swapaxes((ids.astype(np.int64) << 16) | 7, 1, 2).astype(np.int32)
        for rows in (num_members * 26, num_members * 26 - 1):
            common = dict(
                tp_size=tp_size, slots_per_rank=slots_per_rank, rows=rows, routes=4096
            )
            for ep in (hot, 5):
                plan = exchange_plan(
                    jnp.asarray(words),
                    jnp.array([ep], jnp.int32),
                    interpret=interpret,
                    **common,
                )
                want = reference(jnp.asarray(words), ep, **common)
                check(plan, want)
            assert bool(plan.overflow) == (rows < num_members * 26)


# (members, TP size, slots per rank, first rank): the last member reaches 8
# ranks of the first rank's TP column from it on: ranks 0, 4, ..., 28 (column 0) and
# 3, 7, ..., 31 (column 3, bit 31) of DP 8 x TP 4 (the first reach word), and
# ranks 32, 36, ..., 60 and 35, 39, ..., 63 of DP 16 x TP 4 (the second).
ONE_SENDER_LAYOUTS = [(8, 4, 16, 0), (16, 4, 8, 32), (8, 4, 16, 3), (16, 4, 8, 35)]


def test_plan_kernel_counts_one_members_rows_to_a_tp_column():
    """Interpret mode: one member sends to every rank of a TP column while
    the others send nothing, so its rows to that column alone decide (each
    rank receives one row per token, and its routes stay below the rows):
    as many rows as it sends fit, one row fewer does not."""
    _one_sender_case(ONE_SENDER_LAYOUTS[0], [0, 1, 4, 31], interpret=True)
    # Ranks of both reach words, in TP column 0 and in another column.
    _one_sender_case(ONE_SENDER_LAYOUTS[1], [0, 5, 32, 33, 60, 63], interpret=True)
    # The same with the rows sent to TP column 3.
    _one_sender_case(ONE_SENDER_LAYOUTS[2], [0, 3, 30, 31], interpret=True)
    _one_sender_case(ONE_SENDER_LAYOUTS[3], [3, 34, 35, 63], interpret=True)


def _one_sender_case(layout, ranks, interpret):
    # At 128 tokens: the last member (past row 0 and the first 8-row group of
    # the plan's member rows) routes each token to one slot on each of the
    # layout's 8 ranks of one TP column and leaves its other routes empty; the
    # other members' tokens are unrouted. It sends 8 * 128 = 1024 rows to that
    # column, and each of those ranks receives 128.
    num_members, tp_size, slots_per_rank, first = layout
    num_tokens = 128
    ids = np.full((num_members, num_tokens, TOPK), -1, np.int64)
    slot = np.arange(num_tokens) % slots_per_rank
    reached = range(first, first + 8 * tp_size, tp_size)
    for k, rank in enumerate(reached):
        ids[num_members - 1, :, k] = rank * slots_per_rank + slot
    words = np.swapaxes((ids << 16) | 7, 1, 2).astype(np.int32)
    sent = len(reached) * num_tokens
    for rows in (sent, sent - 1):
        common = dict(
            tp_size=tp_size, slots_per_rank=slots_per_rank, rows=rows, routes=4096
        )
        for ep in ranks:
            plan = exchange_plan(
                jnp.asarray(words),
                jnp.array([ep], jnp.int32),
                interpret=interpret,
                **common,
            )
            check(plan, reference(jnp.asarray(words), ep, **common))
            assert bool(plan.overflow) == (rows < sent)


def test_the_plan_kernel_takes_the_served_layouts():
    for num_members, tp_size, num_tokens, slots in [(8, 4, 104, 16), (16, 4, 128, 8)]:
        assert exchange_plan_supported(
            num_members=num_members,
            tp_size=tp_size,
            num_tokens=num_tokens,
            topk=TOPK,
            slots_per_rank=slots,
        )
    # Past 128 tokens per member or 64 ranks the exchange keeps XLA's ops.
    assert not exchange_plan_supported(
        num_members=16, tp_size=4, num_tokens=256, topk=TOPK, slots_per_rank=8
    )
    assert not exchange_plan_supported(
        num_members=32, tp_size=4, num_tokens=128, topk=TOPK, slots_per_rank=4
    )
    # A TP size that does not divide 32 only up to 32 ranks (one reach word).
    assert exchange_plan_supported(
        num_members=8, tp_size=3, num_tokens=104, topk=TOPK, slots_per_rank=16
    )
    assert not exchange_plan_supported(
        num_members=16, tp_size=3, num_tokens=104, topk=TOPK, slots_per_rank=16
    )
    # Top-k past the 4-bit counters, or route counters past one byte over the
    # members.
    assert not exchange_plan_supported(
        num_members=8, tp_size=4, num_tokens=104, topk=16, slots_per_rank=16
    )
    assert exchange_plan_supported(
        num_members=25, tp_size=1, num_tokens=104, topk=TOPK, slots_per_rank=16
    )
    assert not exchange_plan_supported(
        num_members=26, tp_size=1, num_tokens=104, topk=TOPK, slots_per_rank=16
    )


# DP 8 x TP 4 of 104 tokens, top-10, 16 slots per rank: taken. Each case
# misses one requirement: 128 tokens per member, 64 EP ranks (17 x 4), past
# 32 ranks a TP size dividing 32 (16 x 3), top-k at most 15, the members'
# route counters within one byte (26 x 10), and an exact multiply-shift
# division of the slots by 1000 slots per rank on 64 ranks.
_PLAN_SHAPE = dict(
    num_members=8, tp_size=4, num_tokens=104, topk=TOPK, slots_per_rank=16
)
_PLAN_REFUSALS = {
    "num_tokens": dict(num_tokens=129),
    "ranks": dict(num_members=17),
    "tp_size_past_32_ranks": dict(num_members=16, tp_size=3),
    "topk": dict(topk=16),
    "route_counters": dict(num_members=26, tp_size=1),
    "slot_divider": dict(num_members=16, slots_per_rank=1000),
}


@pytest.mark.parametrize("case", sorted(_PLAN_REFUSALS))
def test_plan_kernel_refuses_each_unsupported_shape(case):
    """`exchange_plan_supported` is False for a shape that misses one
    requirement, and `exchange_plan` raises on it before building its
    kernel."""
    assert exchange_plan_supported(**_PLAN_SHAPE)
    shape = dict(_PLAN_SHAPE, **_PLAN_REFUSALS[case])
    assert not exchange_plan_supported(**shape)
    words = jnp.zeros(
        (shape["num_members"], shape["topk"], shape["num_tokens"]), jnp.int32
    )
    with pytest.raises(ValueError, match="exchange_plan does not take"):
        exchange_plan(
            words,
            jnp.zeros((1,), jnp.int32),
            tp_size=shape["tp_size"],
            slots_per_rank=shape["slots_per_rank"],
            rows=256,
            routes=1024,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("num_tokens", TOKENS)
def test_plan_kernel_matches_the_xla_plan_on_tpu(layout, num_tokens):
    """Compiled for TPU: the same cases at every rank."""
    _require_tpu()
    _run(layout, num_tokens, lambda n, rng: range(n), interpret=False)


@pytest.mark.tpu_test
def test_plan_kernel_sums_route_counters_up_to_the_byte_bound_on_tpu():
    """Compiled for TPU: 25 members at top-10 and 128 tokens, every rank."""
    _require_tpu()
    _run((25, 1, 16), 128, lambda n, rng: range(n), interpret=False)


@pytest.mark.tpu_test
@pytest.mark.parametrize("hot", HOT_RANKS)
@pytest.mark.parametrize("num_tokens", [26, 128])
def test_plan_kernel_reads_whole_byte_sums_at_the_route_bound_on_tpu(num_tokens, hot):
    """Compiled for TPU: the hot rank's route bound, every rank."""
    _require_tpu()
    _byte_bound_case(num_tokens, hot, range(25), interpret=False)


@pytest.mark.tpu_test
def test_plan_kernel_counts_received_rows_when_routes_exceed_the_rows_on_tpu():
    """Compiled for TPU: the received-row count alone decides the overflow,
    at the first of 32 ranks and the last of 64."""
    _require_tpu()
    _received_rows_case(interpret=False)


@pytest.mark.tpu_test
def test_plan_kernel_counts_one_members_rows_to_a_tp_column_on_tpu():
    """Compiled for TPU: one member's rows to a TP column alone decide the
    overflow, at every rank of both layouts."""
    _require_tpu()
    for layout in ONE_SENDER_LAYOUTS:
        _one_sender_case(layout, range(layout[0] * layout[1]), interpret=False)
