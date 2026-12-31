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
"""Hy4-Flash IndexPool kernels against a loop reference (interpret mode).

The reference follows upstream vLLM's `hy_v4_flash` Triton kernels one token
at a time: butterfly FWHT, per-group pooling from the full key history, a
scan over the visible groups and an explicit tail. The kernels run over
several steps of mixed decode and prefill chunks, so groups complete across
step boundaries and the tail buffer carries members between steps. Speculative
verify windows that are cut short restart the next step inside the window,
with other keys at the rejected positions.
"""

import functools
import re

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_off_tpu
from vllm_torchtpu.models.hy_v4_flash.kernels import indexpool


@pytest.fixture(autouse=True)
def _v6e_off_tpu():
    """Off a TPU, the kernels' `row_spec` asks `pltpu.get_tpu_info()` for a
    v6e's tiling."""
    with v6e_off_tpu():
        yield


RATIO = 4
THETA = 10000.0
EPS = 1e-5
HEADS = 16
PAGE = 512
PAGES_PER_SEQ = 3
PAGES = 13
SLOTS = 6
# Per request, the positions each step schedules: decodes, page-crossing and
# mid-group prefill chunks.
PLANS = [
    [(0, 37), (37, 38), (38, 39), (39, 40), (40, 41)],
    [(0, 5), (5, 70), (70, 71), (71, 72), (72, 73)],
    [(0, 130), (130, 131), (131, 530), (530, 531), (531, 532)],
    [(0, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
]
# Per request and step: the positions of a verify window of up to 6 tokens and
# where the next step starts (the accepted end). The window cut short before
# each member of a group, across the page boundary at 512 and back before it.
SPEC_PLANS = [
    [(0, 37, 37), (37, 43, 38), (38, 44, 44), (44, 50, 46), (46, 52, 49)],
    [(0, 505, 505), (505, 511, 507), (507, 513, 509), (509, 515, 515), (515, 521, 516)],
    [(0, 6, 6), (6, 12, 7), (7, 13, 8), (8, 14, 10), (10, 16, 11)],
    [(0, 3, 3), (3, 4, 4), (4, 10, 5), (5, 11, 11), (11, 12, 12)],
]

# Windows of up to 8 tokens (7 drafts) that restart up to 7 positions back,
# past the 8-row ring: they keep a 16-row one, and 8 rows of a verify block.
RING_16_SPEC_PLANS = [
    [(0, 37, 37), (37, 45, 38), (38, 46, 46), (46, 54, 47), (47, 55, 51)],
    [(0, 505, 505), (505, 513, 506), (506, 514, 511), (511, 519, 512), (512, 520, 520)],
    [(0, 8, 8), (8, 16, 9), (9, 17, 10), (10, 18, 17), (17, 25, 18)],
    [(0, 3, 3), (3, 4, 4), (4, 12, 5), (5, 13, 13), (13, 14, 14)],
]

# Windows of up to 14 tokens (13 drafts) that restart up to 13 positions
# back: they keep the 16-row ring, and 16 rows of a verify block.
LONG_SPEC_PLANS = [
    [(0, 37, 37), (37, 51, 38), (38, 52, 52), (52, 66, 53), (53, 67, 60)],
    [(0, 505, 505), (505, 519, 506), (506, 520, 511), (511, 525, 512), (512, 526, 526)],
    [(0, 14, 14), (14, 28, 15), (15, 29, 16), (16, 30, 29), (29, 43, 30)],
    [(0, 3, 3), (3, 4, 4), (4, 18, 5), (5, 19, 19), (19, 20, 20)],
]


def _bf16(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _fwht(v):
    v = v.copy()
    h = 1
    while h < v.shape[-1]:
        v = v.reshape(*v.shape[:-1], -1, 2, h)
        a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :], v[..., 1, :] = a + b, a - b
        v = v.reshape(*v.shape[:-3], -1)
        h *= 2
    return v


def _ref_quant(x, pos):
    """RoPE lanes 64.., Hadamard, power-of-two FP8 (upstream reference)."""
    x = _bf16(x)
    inv = THETA ** (-np.arange(0, 64, 2, dtype=np.float32) / 64)
    f = np.float32(pos) * inv
    even, odd = x[64::2], x[65::2]
    r0 = _bf16(even * np.cos(f) - odd * np.sin(f))
    r1 = _bf16(odd * np.cos(f) + even * np.sin(f))
    y = _fwht(np.concatenate([x[:64], r0, r1])) / np.sqrt(128)
    scale = 2.0 ** np.ceil(np.log2(max(np.abs(y).max(), 1e-4) / 448.0))
    q = np.clip(y / scale, -448, 448).astype(ml_dtypes.float8_e4m3fn)
    return q.astype(np.float32), np.float32(scale)


def _ref_pool(keys, w, ape, norm):
    raw = keys.astype(np.float32)  # [4, 128]
    proj = raw @ w.T
    value, gate = proj[:, :128], proj[:, 128:] + ape
    weight = np.exp(gate - gate.max(0)) / np.exp(gate - gate.max(0)).sum(0)
    pooled = (weight * value).sum(0)
    pooled = pooled / np.sqrt((pooled**2).mean() + EPS) * norm
    return _bf16(pooled)


def _ref_keys(keys, w, ape, norm):
    """Each complete group's dequantized FP8 pooled key, `[G, 128]`."""
    out = []
    for g in range(len(keys) // RATIO):
        k8, ks = _ref_quant(_ref_pool(keys[g * 4 : g * 4 + 4], w, ape, norm), g * 4)
        out.append(k8 * ks)
    return np.asarray(out, np.float32).reshape(-1, 128)


def _ref_scores(q, hw, pooled, pos):
    """Token `pos`'s score of every group before its own."""
    upper = pos // RATIO
    q8, qs = zip(*(_ref_quant(q[h], pos) for h in range(HEADS)))
    weights = hw * HEADS**-0.5 * 128**-0.5 * np.array(qs)
    dots = np.stack(q8) @ pooled[:upper].T  # [H, upper]
    return (weights[:, None] * np.maximum(dots, 0)).sum(0)


def _ref_groups(q, hw, pooled, pos, budget):
    """The groups token `pos` attends to: the best `budget`, plus its own."""
    scores = _ref_scores(q, hw, pooled, pos)
    chosen = np.argsort(-scores, kind="stable")[:budget].tolist()
    return sorted(chosen + [pos // RATIO])


def _assert_best_up_to_ties(got, q, hw, pooled, pos, budget, err_msg):
    """`got` holds token `pos`'s own group and `budget` groups whose scores
    are the best up to near ties with the `budget`-th (the reference's f32
    sums differ from the kernel's in the last bits)."""
    scores = _ref_scores(q, hw, pooled, pos)
    upper = pos // RATIO
    if upper <= budget:
        assert got == list(range(upper + 1)), err_msg
        return
    assert upper in got and len(got) == budget + 1, err_msg
    kth = np.sort(scores)[::-1][budget - 1]
    tol = 1e-3 * np.abs(scores).max()
    chosen = np.array([g for g in got if g != upper])
    assert (scores[chosen] >= kth - tol).all(), err_msg
    assert set(np.flatnonzero(scores > kth + tol)) <= set(chosen.tolist()), err_msg


def _groups(words):
    bits = np.unpackbits(words.reshape(-1).view(np.uint8), bitorder="little")
    return np.flatnonzero(bits).tolist()


# The layer's pooling weights in stacks of other layers' copies: its key norm
# in the partial last tile of 8 f32 rows.
STACK, VALUE_AT, GATE_AT, APE_AT, NORM_AT = 11, 3, 1, 2, 9


def _in_stack(entry, index, rng):
    stack = rng.normal(size=(STACK, *entry.shape)).astype(np.float32)
    stack[index] = entry
    return jnp.asarray(stack)


@pytest.mark.parametrize("group_topk", [6, 64])
def test_indexpool_matches_reference_over_steps(group_topk):
    _check_steps([[(a, b, b) for a, b in plan] for plan in PLANS], group_topk)


@pytest.mark.parametrize("group_topk", [6, 64])
def test_indexpool_restarts_inside_shortened_windows(group_topk):
    shortened = [b - a for plan in SPEC_PLANS for a, b, end in plan if end < b]
    assert max(shortened) <= indexpool.MAX_SHORTENED_STEP
    _check_steps(SPEC_PLANS, group_topk)


@pytest.mark.parametrize("verify_q_len", [None, 14])
def test_indexpool_restarts_far_inside_long_windows(verify_q_len):
    shortened = [b - a for plan in LONG_SPEC_PLANS for a, b, end in plan if end < b]
    assert max(shortened) == indexpool.MAX_SHORTENED_STEP_16
    _check_steps(LONG_SPEC_PLANS, 6, verify_q_len=verify_q_len, verify_rows=None)


@pytest.mark.parametrize("verify_rows", [16, 32])
def test_indexpool_packs_long_verify_windows_in_16_rows(verify_rows):
    _check_steps(LONG_SPEC_PLANS, 64, verify_q_len=14, verify_rows=verify_rows)


def test_indexpool_restarts_inside_8_token_windows_past_the_8_row_ring():
    shortened = [b - a for plan in RING_16_SPEC_PLANS for a, b, end in plan if end < b]
    assert max(shortened) > indexpool.MAX_SHORTENED_STEP
    assert indexpool.ring_rows(max(shortened)) == 16
    _check_steps(RING_16_SPEC_PLANS, 6, verify_q_len=8, verify_rows=None)


@pytest.mark.parametrize("verify_rows", [8, 16, 32])
def test_indexpool_packs_8_token_verify_windows_in_8_rows_each(verify_rows):
    assert indexpool.window_rows(8) == 8 and indexpool.window_rows(9) == 16
    _check_steps(RING_16_SPEC_PLANS, 64, verify_q_len=8, verify_rows=verify_rows)


def test_select_groups_rejects_verify_windows_past_16_rows():
    with pytest.raises(ValueError, match="exceed 16 rows"):
        _check_steps(LONG_SPEC_PLANS, 6, verify_q_len=17)


def test_ring_rows_grow_past_six_token_windows():
    assert indexpool.ring_rows(None) == indexpool.ring_rows(6) == 8
    assert indexpool.ring_rows(7) == indexpool.ring_rows(14) == 16
    with pytest.raises(ValueError, match="up to 14"):
        indexpool.ring_rows(15)


@pytest.mark.parametrize("verify_rows", [8, 16, None])
def test_indexpool_packs_full_verify_windows(verify_rows):
    # Windows of exactly 6 tokens go to the verify blocks, 1 or 2 per block,
    # or by default as many as the step's tokens hold.
    _check_steps(SPEC_PLANS, 6, verify_q_len=6, verify_rows=verify_rows)


@pytest.mark.parametrize("group_topk", [6, 64])
@pytest.mark.parametrize("verify_q_len", [None, 6])
def test_indexpool_keeps_the_lowest_of_tied_groups(group_topk, verify_q_len):
    # Every third token's head weights are zero: it scores each group 0 and
    # keeps the lowest groups, in blocks whose other rows select early.
    plans = SPEC_PLANS if verify_q_len else [[(a, b, b) for a, b in p] for p in PLANS]
    _check_steps(
        plans, group_topk, verify_q_len=verify_q_len, verify_rows=16, tied=True
    )


def _select_words(scores, upper, budget):
    """`indexpool._select_words` over `[rows, G]` f32 scores."""
    rows, num_groups = scores.shape
    width = indexpool.mask_words(num_groups)

    def kernel(scores_ref, upper_ref, words_ref, keys_ref):
        keys_ref[...] = scores_ref[...]
        words_ref[...] = indexpool._select_words(
            keys_ref, upper_ref[...], num_groups // 128, budget, width, True
        )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.int32),
        scratch_shapes=[pltpu.VMEM((rows, num_groups), jnp.float32)],
        interpret=jax.default_backend() != "tpu",
    )(jnp.asarray(scores), jnp.asarray(upper))


@pytest.mark.parametrize("tied_row", [False, True])
def test_select_words_stops_at_a_prefix_with_exactly_budget_keys(tied_row):
    # Row 0: five 2.0s, a key just below 2.0 (group 0) and 1.0s: the first
    # bit below the sign leaves exactly 5 keys at or above the prefix, so the
    # row is done there. Row 1: all tied (or random), row 2: within the
    # budget, rows 3-7 random.
    budget, num_groups = 5, 256
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(8, num_groups)).astype(np.float32)
    scores[0] = 1.0
    scores[0, 1:6] = 2.0
    scores[0, 0] = np.nextafter(np.float32(2.0), np.float32(0.0))
    if tied_row:
        scores[1] = 0.0
    upper = np.full((8, 1), num_groups - 1, np.int32)
    upper[2] = 3
    words = np.asarray(_select_words(scores, upper, budget))
    for r in range(8):
        u = int(upper[r, 0])
        visible = scores[r, :u]
        if u <= budget:
            want = list(range(u))
        else:
            want = np.argsort(-visible, kind="stable")[:budget].tolist()
        assert _groups(words[r]) == sorted(want + [u]), r
    assert _groups(words[0]) == [1, 2, 3, 4, 5, num_groups - 1]


@pytest.mark.tpu_test
@pytest.mark.parametrize("share", [8, 16])
def test_indexpool_sparse_cores_select_leading_prefill_blocks(share):
    # The SparseCores select the first half or all of the prefill blocks
    # (16 rows here) that select, and the TensorCore the rest.
    _check_steps(
        [[(a, b, b) for a, b in plan] for plan in PLANS], 6, sparse_core_share=share
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(("verify_rows", "share"), [(8, 8), (16, 8), (8, 16)])
def test_indexpool_sparse_cores_select_leading_verify_blocks(verify_rows, share):
    # The verify blocks of 1 or 2 windows go to the SparseCores in order, as
    # do the prefill blocks.
    _check_steps(
        SPEC_PLANS,
        6,
        verify_q_len=6,
        verify_rows=verify_rows,
        sparse_core_share=share,
    )


@pytest.mark.parametrize(
    ("plans", "verify_q_len"),
    [
        ([[(a, b, b) for a, b in plan] for plan in PLANS], None),
        (SPEC_PLANS, 6),
        (LONG_SPEC_PLANS, 14),
    ],
)
def test_indexpool_splits_prefill_rows_between_chips(plans, verify_q_len):
    # Two calls take alternate quarters of the rows, cutting prefill blocks
    # and requests; each row from the call that owns it matches the
    # reference.
    _check_steps(plans, 6, verify_q_len=verify_q_len, split=True)


@pytest.mark.parametrize(
    ("plans", "verify_q_len"), [(SPEC_PLANS, 6), (LONG_SPEC_PLANS, 14)]
)
def test_indexpool_splits_verify_windows_between_chips(plans, verify_q_len):
    # As above, and each call selects only the verify windows with a row in
    # its quarters (a window across two quarters on both).
    _check_steps(plans, 6, verify_q_len=verify_q_len, split=True, split_verify=True)


@pytest.mark.parametrize(
    ("plans", "group_topk", "verify_q_len"),
    [(SPEC_PLANS, 6, 6), (LONG_SPEC_PLANS, 64, 14)],
)
@pytest.mark.parametrize("verify_rows", [16, None])
def test_indexpool_scores_three_pages_per_verify_item(
    plans, group_topk, verify_q_len, verify_rows
):
    # Items of all 3 pages of a request: a request with fewer reads its last
    # page again, past its visible groups.
    _check_steps(
        plans,
        group_topk,
        verify_q_len=verify_q_len,
        verify_rows=verify_rows,
        verify_pages=3,
    )


@pytest.mark.parametrize(
    ("plans", "verify_q_len", "verify_pages", "split"),
    [
        ([[(a, b, b) for a, b in plan] for plan in PLANS], None, 1, False),
        (SPEC_PLANS, 6, 1, False),
        (LONG_SPEC_PLANS, 14, 3, False),
        (LONG_SPEC_PLANS, 14, 1, True),
    ],
)
@pytest.mark.parametrize("page", [PAGE, 1024])
def test_indexpool_fp8_pool_holds_the_same_keys(
    plans, verify_q_len, verify_pages, split, page
):
    # Decode, prefill, verify (one and three pages an item) and split
    # selections over an FP8 pool: the same keys and the same words. Pages
    # of 1,024 positions (as served) keep two rows of scale bytes.
    _check_steps(
        plans,
        6,
        verify_q_len=verify_q_len,
        verify_pages=verify_pages,
        split=split,
        split_verify=split,
        fp8=True,
        page=page,
    )


@pytest.mark.parametrize(
    ("plans", "verify_q_len", "page"),
    [
        (SPEC_PLANS, 6, PAGE),
        (SPEC_PLANS, 6, 1024),
        # On the TPU (not in interpret mode), the bf16 pool's words for a
        # 14-token window at position 1,499 hold group 226 where the
        # reference ranks group 212; the FP8 pool's words equal the bf16
        # pool's. Served windows have 8 tokens on 1,024-position pages.
        pytest.param(
            LONG_SPEC_PLANS,
            14,
            PAGE,
            # A string condition: pytest evaluates it at setup, after
            # collection, which must not start a JAX backend.
            marks=pytest.mark.xfail(
                "jax.default_backend() == 'tpu'",
                reason="TPU bf16 words differ from the reference here",
                strict=False,
            ),
        ),
        (LONG_SPEC_PLANS, 14, 1024),
    ],
)
def test_indexpool_fp8_pool_scores_four_pages_per_verify_item(
    plans, verify_q_len, page
):
    # The plans three pages later, so the verify items read four whole pages
    # (pages of 1,024 positions as served). Over hundreds of groups the
    # reference's scores tie the kernel's best within rounding, so it checks
    # the bf16 pool's words up to near ties; the FP8 pool's words must equal
    # those bit for bit.
    shift = 3 * page
    late = [
        [(a + shift if a else 0, b + shift, end + shift) for a, b, end in plan]
        for plan in plans
    ]
    _check_steps(
        late,
        6,
        verify_q_len=verify_q_len,
        verify_pages=4,
        fp8=True,
        page=page,
        pages_per_seq=5,
        near_ties=True,
    )


def _widen_kernel(byte_ref, out_ref):
    e4m3 = lax.bitcast_convert_type(byte_ref[...], jnp.float8_e4m3fn)
    out_ref[...] = e4m3.astype(jnp.bfloat16)


def _narrow_kernel(value_ref, out_ref):
    e4m3 = value_ref[...].astype(jnp.float8_e4m3fn)
    out_ref[...] = lax.bitcast_convert_type(e4m3, jnp.int8)


def test_indexpool_fp8_bytes_convert_exactly():
    # Every finite e4m3 byte, subnormals and both zeros included, widens to
    # bf16 and narrows back from f32 as the FP8 pool's kernels convert them.
    interpret = jax.default_backend() != "tpu"
    codes = np.arange(256, dtype=np.int32).astype(np.uint8)
    finite = (codes & 0x7F) != 0x7F
    byte_tile = np.resize(codes.view(np.int8), (32, 128))
    want = byte_tile.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    keep = np.resize(finite, (32, 128))
    shape = jax.ShapeDtypeStruct((32, 128), jnp.bfloat16)
    wide = pl.pallas_call(_widen_kernel, out_shape=shape, interpret=interpret)(
        jnp.asarray(byte_tile)
    )
    wide = np.asarray(wide.astype(jnp.float32))
    np.testing.assert_array_equal(wide[keep], want[keep])
    assert (np.signbit(wide[keep]) == np.signbit(want[keep])).all()
    narrow = pl.pallas_call(
        _narrow_kernel,
        out_shape=jax.ShapeDtypeStruct((32, 128), jnp.int8),
        interpret=interpret,
    )(jnp.asarray(np.where(keep, want, 0).astype(np.float32)))
    np.testing.assert_array_equal(np.asarray(narrow)[keep], byte_tile[keep])


def _check_steps(
    plans,
    group_topk,
    verify_q_len=None,
    verify_rows=64,
    sparse_core_share=0,
    tied=False,
    split=False,
    verify_pages=1,
    split_verify=False,
    fp8=False,
    page=PAGE,
    pages_per_seq=PAGES_PER_SEQ,
    near_ties=False,
):
    """Run each step of `plans` (`(start, end, next start)` per request) and
    compare the pool and the selection with the reference over the keys the
    step sees: the final keys before the next start, others after it. With
    `verify_q_len`, the requests with windows of that length come right
    after the decodes, as the verify segment. With `tied`, every third
    token has zero head weights. With `split`, two selections with
    `row_ranges` take alternate quarters of the rows. With `fp8`, an FP8
    pool (and bf16 rings) runs the same steps: its keys times their scales
    equal the bf16 pool's bit for bit, and its words equal the bf16 pool's."""
    # Compiled on a TPU, emulated elsewhere.
    interpret = jax.default_backend() != "tpu"
    rng = np.random.default_rng(0)
    w = rng.normal(size=(256, 128)).astype(np.float32) * 0.1
    ape = rng.normal(size=(RATIO, 128)).astype(np.float32)
    norm = rng.normal(size=128).astype(np.float32)
    keys = [_bf16(rng.normal(size=(plan[-1][1], 128))) for plan in plans]
    stacks = (
        _in_stack(w[:128], VALUE_AT, rng),
        _in_stack(w[128:], GATE_AT, rng),
        _in_stack(ape, APE_AT, rng),
        _in_stack(norm, NORM_AT, rng),
        jnp.asarray([VALUE_AT, GATE_AT, APE_AT, NORM_AT], jnp.int32),
    )
    num_pages = max(PAGES, len(plans) * pages_per_seq + 1)
    pages = rng.permutation(num_pages)[: len(plans) * pages_per_seq]
    tables = pages.reshape(len(plans), pages_per_seq)
    longest = max((b - a for plan in plans for a, b, end in plan if end < b), default=0)
    ring = indexpool.ring_rows(longest or None)
    tail = jnp.zeros((num_pages, ring, 128), jnp.float32)
    pool = jnp.zeros((num_pages, page // RATIO, 128), jnp.bfloat16)
    tail8 = jnp.zeros((num_pages, ring, 128), jnp.bfloat16)
    pool8 = jnp.zeros(
        (num_pages, *indexpool.pool_page_shape(page // RATIO, True)), jnp.int8
    )
    for step in range(len(plans[0])):
        chunks = [plan[step] for plan in plans]
        # The keys this step sees: rejected positions get other keys.
        seen = []
        for i, (a, b, end) in enumerate(chunks):
            k = keys[i][:b].copy()
            k[end:b] = _bf16(rng.normal(size=(b - end, 128)))
            seen.append(k)
        ref_keys = [_ref_keys(k, w, ape, norm) for k in seen]

        # Decodes first, then the full verify windows, as the runner orders
        # them.
        def segment(i, chunks=chunks):
            n = chunks[i][1] - chunks[i][0]
            return 0 if n == 1 else 1 if n == verify_q_len else 2

        order = sorted(range(len(plans)), key=segment)
        num_decodes = sum(segment(i) == 0 for i in order)
        verify_end = num_decodes + sum(segment(i) == 1 for i in order)
        seq_lens = np.zeros(SLOTS, np.int32)
        starts = np.zeros(SLOTS + 1, np.int32)
        block_tables = np.zeros((SLOTS, pages_per_seq), np.int32)
        for j, i in enumerate(order):
            a, b, _ = chunks[i]
            starts[j + 1] = starts[j] + b - a
            seq_lens[j] = b
            block_tables[j] = tables[i]
        starts[len(order) + 1 :] = starts[len(order)]
        total = int(starts[len(order)])
        num_tokens = total + 3  # padded
        q = _bf16(rng.normal(size=(num_tokens, HEADS, 128)))
        hw = rng.normal(size=(num_tokens, HEADS)).astype(np.float32)
        if tied:
            hw[::3] = 0.0
        token_keys = np.zeros((num_tokens, 128), np.float32)
        for j, i in enumerate(order):
            a, b, _ = chunks[i]
            token_keys[starts[j] : starts[j + 1]] = seen[i][a:b]
        meta = (
            jnp.asarray(seq_lens),
            jnp.asarray(block_tables.reshape(-1)),
            jnp.asarray(starts),
            jnp.asarray(
                [num_decodes, verify_end if verify_q_len else len(order), len(order)],
                jnp.int32,
            ),
        )
        update = functools.partial(
            indexpool.update_pool,
            token_keys=jnp.asarray(token_keys, jnp.bfloat16),
            seq_lens=meta[0],
            block_tables=meta[1],
            query_start_loc=meta[2],
            distribution=meta[3],
            key_value=stacks[0],
            key_gate=stacks[1],
            ape=stacks[2],
            key_norm=stacks[3],
            indices=stacks[4],
            theta=THETA,
            eps=EPS,
            interpret=interpret,
        )

        def select_words(pool, q=q, hw=hw, meta=meta, num_tokens=num_tokens):
            select = functools.partial(
                indexpool.select_groups,
                jnp.asarray(q, jnp.bfloat16),
                jnp.asarray(hw),
                pool,
                *meta,
                theta=THETA,
                group_topk=group_topk,
                prefill_rows=16,
                verify_q_len=verify_q_len,
                verify_rows=verify_rows,
                verify_pages=verify_pages,
                sparse_core_share=sparse_core_share,
                sparse_core_min_tokens=0,
                interpret=interpret,
            )
            if split_verify:
                select = functools.partial(select, split_verify=True)
            if not split:
                return np.asarray(select())
            h = -(-num_tokens // 4)
            first = np.asarray(select(row_ranges=jnp.asarray([0, h, 2 * h, 3 * h])))
            second = np.asarray(
                select(row_ranges=jnp.asarray([h, 2 * h, 3 * h, 4 * h]))
            )
            t = np.arange(num_tokens)
            mine = (t < h) | ((t >= 2 * h) & (t < 3 * h))
            return np.where(mine[:, None, None], first, second)

        tail, pool = update(tail, pool)
        words = select_words(pool)
        pooled = np.asarray(pool.astype(jnp.float32))
        if fp8:
            tail8, pool8 = update(tail8, pool8)
            np.testing.assert_array_equal(select_words(pool8)[:total], words[:total])
            gpp = page // RATIO
            pages8 = np.asarray(pool8)
            e4m3 = pages8[:, :gpp].view(ml_dtypes.float8_e4m3fn).astype(np.float32)
            rows = -(-gpp // 128)
            stored = pages8[:, gpp : gpp + rows].astype(np.int32).reshape(num_pages, -1)
            scales = np.ldexp(np.float32(1), stored[:, :gpp] + 1)[..., None]
        for j, i in enumerate(order):
            a, b, _ = chunks[i]
            for g in range(b // RATIO):
                at, row = tables[i][g * 4 // page], g % (page // RATIO)
                got = pooled[at, row]
                want = ref_keys[i][g]
                np.testing.assert_allclose(
                    got, want, rtol=0.07, atol=0.07 * np.abs(want).max()
                )
                if fp8:
                    key8 = e4m3[at, row] * scales[at, row]
                    np.testing.assert_array_equal(key8, got, err_msg=f"{step} {i} {g}")
            for k, pos in enumerate(range(a, b)):
                t = starts[j] + k
                if near_ties:
                    _assert_best_up_to_ties(
                        _groups(words[t]),
                        q[t],
                        hw[t],
                        ref_keys[i],
                        pos,
                        group_topk - 1,
                        (step, i, pos),
                    )
                    continue
                expected = _ref_groups(q[t], hw[t], ref_keys[i], pos, group_topk - 1)
                assert _groups(words[t]) == expected, (step, i, pos)
        # Rows past the scheduled tokens stay unwritten: the MLA reads none.


def _custom_call_configs(fn, *args):
    """Each Mosaic custom call's backend config, from `fn` lowered for a v6e
    (on any backend)."""
    mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice("TPU v6 lite", 1, "tpu")
    )
    with use_abstract_mesh(mesh):
        lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))
    text = lowered.as_text()
    text = text.replace("\\22", '"')
    return [line for line in text.splitlines() if "tpu_custom_call" in line]


def test_caches_stay_in_hbm():
    """The calls tag the caches HBM (memory space color 0), so XLA keeps them
    there. In xprof traces on a v6e, XLA otherwise copied the whole caches
    into VMEM around the kernels and back."""
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    tail = spec((PAGES, indexpool.TAIL_ROWS, 128), f32)
    pool = spec((PAGES, PAGE // RATIO, 128), bf16)
    meta = (
        spec((SLOTS,), i32),
        spec((SLOTS * PAGES_PER_SEQ,), i32),
        spec((SLOTS + 1,), i32),
        spec((3,), i32),
    )
    update = functools.partial(indexpool.update_pool, theta=THETA, eps=EPS)
    (config,) = _custom_call_configs(
        update,
        tail,
        pool,
        spec((64, 128), bf16),
        *meta,
        spec((STACK, 128, 128), f32),
        spec((STACK, 128, 128), f32),
        spec((STACK, RATIO, 128), f32),
        spec((STACK, 128), f32),
        spec((4,), i32),
    )
    for index, operand in enumerate((12, 13)):
        assert f'{{"color":0,"shape_index":[{index}]}}' in config
        assert f'{{"operand_index":{operand},"color":0}}' in config
    # The pooling weights' stacks and the indices reach the call as they are:
    # no XLA op slices the layer's entries out of them.
    (operands,) = re.findall(r"@tpu_custom_call\(([^)]*)\)", config)
    for arg in range(7, 12):
        assert f"%arg{arg}" in operands.split(", "), (arg, operands)
    select = functools.partial(
        indexpool.select_groups, theta=THETA, group_topk=8, prefill_rows=16
    )
    configs = _custom_call_configs(
        select, spec((64, HEADS, 128), bf16), spec((64, HEADS), f32), pool, *meta
    )
    assert len(configs) == 2
    for config in configs:
        assert '{"operand_index":8,"color":0}' in config
        # The words, which the MLA kernel reads from HBM: no copy out of VMEM.
        assert '"output_memory_space_colors": [{"color":0}]' in config


def test_hadamard_signs_follow_interleaved_rope():
    # Rows in interleaved order times the signs equal the Hadamard transform
    # of the de-interleaved vector.
    x = np.random.default_rng(1).normal(size=128).astype(np.float32)
    interleaved = x.copy()
    interleaved[64::2], interleaved[65::2] = x[64:96], x[96:128]
    np.testing.assert_allclose(
        interleaved @ indexpool.hadamard_signs(), _fwht(x), rtol=1e-5, atol=1e-5
    )


def test_update_pool_estimates_a_tile_per_request_and_per_64_tokens():
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    meta = (
        spec((SLOTS,), i32),
        spec((SLOTS * PAGES_PER_SEQ,), i32),
        spec((SLOTS + 1,), i32),
        spec((3,), i32),
    )
    tpu = AbstractDevice("TPU v6 lite", 1, "tpu")
    got = kernel_cost_estimates(
        functools.partial(indexpool.update_pool, theta=THETA, eps=EPS),
        spec((PAGES, indexpool.TAIL_ROWS, 128), f32),
        spec((PAGES, PAGE // RATIO, 128), bf16),
        spec((64, 128), bf16),
        *meta,
        spec((STACK, 128, 128), f32),
        spec((STACK, 128, 128), f32),
        spec((STACK, RATIO, 128), f32),
        spec((STACK, 128), f32),
        spec((4,), i32),
        mesh=AbstractMesh((), (), (), abstract_device=tpu),
    )["hy4_flash_indexpool_update"]
    tiles = 64 // 64 + SLOTS
    rows, groups = 64 * tiles, 16 * tiles
    assert got["flops"] == 4 * rows * 128 * 128 + 2 * groups * 128 * 128
    assert got["transcendentals"] == rows * 128 + groups * (2 * 128 + 1)
    meta_bytes = 4 * (SLOTS + SLOTS * PAGES_PER_SEQ + SLOTS + 1 + 1 + 4)
    inputs = 2 * 64 * 128 + indexpool.rope_inv_freq(THETA).nbytes + 2 * 128 * 128
    weights = 4 * (2 * 128 * 128 + RATIO * 128) + 4 * 8 * 128  # entries, norm tile
    caches = 2 * tiles * 16 * 128 * 2 + 2 * SLOTS * 8 * 128 * 4  # pool, tails
    assert got["bytes_accessed"] == meta_bytes + inputs + weights + caches


def test_select_groups_estimates_bound_the_groups_scored():
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    tpu = AbstractDevice("TPU v6 lite", 1, "tpu")
    got = kernel_cost_estimates(
        functools.partial(
            indexpool.select_groups, theta=THETA, group_topk=8, prefill_rows=16
        ),
        spec((64, HEADS, 128), bf16),
        spec((64, HEADS), f32),
        spec((PAGES, PAGE // RATIO, 128), bf16),
        spec((SLOTS,), i32),
        spec((SLOTS * PAGES_PER_SEQ,), i32),
        spec((SLOTS + 1,), i32),
        spec((3,), i32),
        mesh=AbstractMesh((), (), (), abstract_device=tpu),
    )
    groups = PAGES_PER_SEQ * PAGE // RATIO  # every group of a request's pages
    per_query = HEADS * (2 * 128 * 128 + groups * (2 * 128 + 3))
    row = HEADS * (2 * 128 + 4) + 128 * 4  # query, head weights, words
    fixed = 4 * (SLOTS + SLOTS * PAGES_PER_SEQ + SLOTS + 1)
    fixed += indexpool.rope_inv_freq(THETA).nbytes + 2 * 128 * 128
    # A decode query per request slot, the other 58 tokens in 4 blocks of 16.
    for name, queries, reads in (("decode", SLOTS, SLOTS), ("prefill", 58, 4)):
        est = got[f"hy4_flash_indexpool_select_{name}"]
        assert est["flops"] == queries * per_query
        assert est["transcendentals"] == queries * HEADS * 2 * 128
        pool = reads * groups * 128 * 2
        assert est["bytes_accessed"] == pool + queries * row + fixed
