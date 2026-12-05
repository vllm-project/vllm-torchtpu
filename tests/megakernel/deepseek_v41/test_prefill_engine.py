# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill engine's window sizes and its warm (W, R) set: every step the
plan can make within the token budget runs an op compiled at warmup."""

import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_engine as pe
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("budget", "window"), [(512, 1024), (1024, 1024), (2048, 2048), (3000, 3072)]
)
def test_the_window_is_the_budget_in_whole_stripes(budget, window):
    assert pe.window_for(budget, 8) == window


@pytest.mark.parametrize(("budget", "max_requests"), [(512, 8), (2048, 8), (2048, 6)])
def test_the_warmup_cases_plan_every_warm_window(budget, max_requests):
    size = pe.window_for(budget, 8)
    planned = set()
    for case in pe.warm_cases(size, max_requests):
        chunks = [
            pp.PromptChunk(i, 0, rows, total, total)
            for i, (total, rows) in enumerate(case)
        ]
        (window,) = pp.step_windows(chunks, (size,), decoder_buckets=pe.DECODER_BUCKETS)
        planned.add((window.size, window.decoder_size))
    assert planned == pe.warm_windows(size, max_requests)


@pytest.mark.parametrize("budget", [512, 2048])
def test_every_step_within_the_budget_runs_a_warm_window(budget):
    """Random steps of up to 8 requests whose prompt rows fit the budget
    (less 4 draft slots a request): middle chunks, final chunks and chunks
    resumed after a prefix hit."""
    size, max_requests = pe.window_for(budget, 8), 8
    warm = pe.warm_windows(size, max_requests)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        k = int(rng.integers(1, max_requests + 1))
        rows = rng.multinomial(budget - 4 * k - k, np.ones(k) / k) + 1
        chunks = []
        for i, n in enumerate(rows):
            start = int(rng.integers(0, 4)) * int(rng.integers(0, 50_000))
            final = bool(rng.integers(0, 2))
            end = start + int(n)
            total = end + 1 if final else end + int(rng.integers(2, 100_000))
            replay = (
                max(start - pp.SWA_WINDOW, 0) if start and rng.integers(0, 2) else 0
            )
            chunks.append(pp.PromptChunk(i, start, end, total, total, replay))
        for window in pp.step_windows(
            chunks, (size,), decoder_buckets=pe.DECODER_BUCKETS
        ):
            assert (window.size, window.decoder_size) in warm, (chunks, window)


@pytest.mark.parametrize(
    ("position", "ratio", "records"),
    [
        (1_048_576, 1, 1_048_576),  # the decoder's indexers: one record a position
        (1_048_576, 2, 524_288),
        (1_048_576, 4, 262_144),
        (458_752, 1, 524_288),  # past one indexer piece: whole pieces
        (600_000, 1, 786_432),
        (100, 2, 16_384),
    ],
)
def test_indexer_columns_follow_the_ratio(position, ratio, records):
    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import stack

    pool = stack.BoundPool(
        bank_rows=(1024 * 1024,),
        block_rows=1024,
        records=(256, 384, 512, 0),
        keys=(712, 752, 792, 640),
        rings=(0, 64, 128),
    )
    spec = ps.PrefillSpec(window=2048, pool=pool, max_position=position)
    assert spec.max_records(ratio) == records


def test_a_family_packed_as_the_decode_one_is_checked_bit_for_bit():
    rng = np.random.default_rng(0)
    decode = rng.standard_normal((43, 16, 8)).astype(np.float32)
    operands = {"router_w": decode[None]}
    assert pe._check_as("router_w", operands, "router_w", decode[:40], np.asarray)
    assert not pe._check_as("router_w", operands, "absent", decode[:40], np.asarray)
    flipped = decode[:40].copy()
    flipped[7, 3, 2] = -flipped[7, 3, 2]
    with pytest.raises(ValueError):
        pe._check_as("router_w", operands, "router_w", flipped, np.asarray)
    with pytest.raises(ValueError):  # transposed
        pe._check_as(
            "router_w", operands, "router_w", np.swapaxes(decode, 1, 2), np.asarray
        )


def test_finals_past_the_deepest_bucket_open_another_window():
    size = pe.window_for(2048, 8)
    chunks = [pp.PromptChunk(i, 0, 240, 241, 241) for i in range(8)]
    windows = pp.step_windows(chunks, (size,), decoder_buckets=pe.DECODER_BUCKETS)
    assert [(w.size, w.decoder_size) for w in windows] == [(size, 512)] * 2
    assert pe.warm_windows(size, 8) == {(size, r) for r in (0, 128, 256, 512)}
