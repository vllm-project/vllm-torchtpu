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
# Copied from tests/kernels/experimental/deepseek_v41/csa2/test_decode_preparation.py at commit cecb9f1467d0ba94b54c566c01823966e5f3d9ab
# (open PR #4467 dropped these regions at 6e9829949c).
"""Layout guards, interpret-mode parity and TPU tests for packed compressor metadata."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    compressor_metadata as cm,
)


def _compact_numpy(
    records: np.ndarray, total_records: int
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy reference for ring-table compaction."""
    n = records.size
    table = np.zeros((n, 2), dtype=np.int32)
    count = 0
    for token, rec in enumerate(records):
        if 0 <= int(rec) < total_records:
            table[count, 0] = token
            table[count, 1] = int(rec)
            count += 1
    return table.reshape(-1), np.array([0, count], dtype=np.int32)


def _reference_compressor_state(
    table: np.ndarray,
    starts: np.ndarray,
    kv_starts: np.ndarray,
    positions: np.ndarray,
    minimum: np.ndarray,
    layout: cm.CompressorLayout,
    total_records: int,
):
    """Independent per-request NumPy reference for compressor state & rings."""
    tokens = positions.size
    requests = table.shape[0]
    cap, stride, offset = (
        layout.state_capacity,
        layout.state_stride,
        layout.state_offset,
    )
    has_prev = np.zeros(tokens, dtype=np.int32)
    valid = np.zeros(tokens, dtype=np.int32)
    write = np.full(tokens, -1, dtype=np.int32)
    read = np.full(tokens, -1, dtype=np.int32)

    for r in range(requests):
        first, end = int(starts[r]), int(starts[r + 1])
        block = int(table[r, 0])
        for row in range(first, end):
            pos = int(positions[row])
            has_prev[row] = int(row != first)
            slot = block * cap + pos % cap
            prev_slot = block * cap + (pos - 1) % cap
            if row >= end - cap:
                write[row] = offset + (slot // cap) * stride + (slot % cap)
            if row == first:
                read[row] = offset + (prev_slot // cap) * stride + (prev_slot % cap)
    # Padded tail rows past starts[-1]: has_prev=1 unless row == starts[-1]
    # on an empty last request.
    last_first = int(starts[requests - 1])
    for row in range(int(starts[-1]), tokens):
        has_prev[row] = int(row != last_first)

    for r in range(requests):
        k_first, k_end = int(kv_starts[r]), int(kv_starts[r + 1])
        replay_start = int(minimum[r])
        for row in range(k_first, k_end):
            pos = int(positions[row])
            in_replay = (
                replay_start > 0 and replay_start <= pos < replay_start + layout.window
            )
            if (pos + 1) % 2 == 0 and not in_replay:
                valid[row] = 1

    wp, wo = _compact_numpy(write, total_records)
    rp, ro = _compact_numpy(read, total_records)
    return has_prev[:, None], valid[:, None], wp, wo, rp, ro


@pytest.mark.parametrize(
    "field,value",
    [
        ("state_capacity", 32),
        ("state_stride", 32),
        ("state_offset", 1),
        ("window", 256),
        ("main_capacity", 64),
        ("index_capacity", 128),
    ],
)
def test_compressor_layout_problem_names_field(field, value):
    default = cm.DEFAULT_COMPRESSOR_LAYOUT
    assert cm.compressor_layout_problem(default) is None
    layout = cm.CompressorLayout(**{field: value})
    problem = cm.compressor_layout_problem(layout)
    assert problem is not None and f"{field}={value}" in problem
    assert layout.tag != default.tag


@pytest.mark.parametrize("state_capacity", [16, 32])
def test_compressor_layout_guard_compiles_fullgraph(state_capacity):
    """Dynamo must inspect a bound layout without a graph break at warmup."""
    import dataclasses

    import torch

    def guard(x):
        layout = dataclasses.replace(
            cm.DEFAULT_COMPRESSOR_LAYOUT, state_capacity=state_capacity
        )
        problem = cm.compressor_layout_problem(layout)
        return x + (1 if problem is None else 2)

    compiled = torch.compile(guard, backend="eager", fullgraph=True, dynamic=False)
    x = torch.zeros(2)
    expected = x + (1 if state_capacity == 16 else 2)
    torch.testing.assert_close(compiled(x), expected)
    torch.testing.assert_close(compiled(x), expected)


def _compressor_inputs(tokens=96, requests=16, columns=8, seed=0, main_columns=None):
    """Random decode batch: some empty requests, padded tail tokens."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, 2 * tokens // requests, requests)
    lengths[0] = 0  # an empty request
    if main_columns is not None and main_columns > 128:
        lengths[1:4] = np.maximum(lengths[1:4], 2)
    while lengths.sum() > tokens - 3:
        lengths[np.argmax(lengths)] -= 1
    starts = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    positions = np.zeros(tokens, np.int32)
    minimum = np.zeros(requests, np.int32)
    for r in range(requests):
        if main_columns is not None and main_columns > 128 and r == 1:
            base = 2 * 128 * 128 + 3  # main col 128 (second 128-lane chunk)
        elif main_columns is not None and main_columns > 128 and r == 2:
            base = 2 * 128 * (main_columns - 1)  # last valid main col
        elif main_columns is not None and main_columns > 128 and r == 3:
            base = 2 * 128 * (main_columns + 2)  # past table width (clamp)
        else:
            base = int(rng.integers(0, 500))
        positions[starts[r] : starts[r + 1]] = base + np.arange(lengths[r])
        if r % 3 == 1 and lengths[r]:
            minimum[r] = max(base - 5, 1)  # bounded replay window hits
    table = rng.integers(0, 40, (requests, columns)).astype(np.int32)
    return tuple(jnp.asarray(x) for x in (table, starts, starts, positions, minimum))


@pytest.mark.parametrize("change", ["table", "starts", "minimum", "dtype"])
def test_compressor_inputs_problem(change):
    table, starts, kv, positions, minimum = _compressor_inputs()
    assert cm.compressor_inputs_problem(table, starts, kv, positions, minimum) is None
    if change == "table":
        table = table[:-1]
    elif change == "starts":
        starts = starts[:-1]
    elif change == "minimum":
        minimum = minimum[:-1]
    else:
        positions = positions.astype(jnp.int16)
    assert cm.compressor_inputs_problem(table, starts, kv, positions, minimum)


@pytest.mark.parametrize(
    "tokens,requests,total", [(96, 16, 640), (192, 32, 640), (288, 48, 200)]
)
def test_compressor_state_packed_matches_reference(tokens, requests, total):
    """Interpret-mode kernel matches an independent NumPy reference."""
    inputs = _compressor_inputs(tokens, requests)
    layout = cm.DEFAULT_COMPRESSOR_LAYOUT
    got = cm.compressor_state_packed(*inputs, total_records=total, interpret=True)
    want = _reference_compressor_state(
        *(np.asarray(x) for x in inputs), layout=layout, total_records=total
    )
    for actual, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), expected)


def _reference_slots(kv_starts, positions, table, capacity, requests):
    token = np.arange(positions.size)
    request = np.minimum((token[:, None] >= kv_starts[None, 1:]).sum(1), requests - 1)
    logical = positions // 2
    column = np.minimum(logical // capacity, table.shape[1] - 1)
    block = table[request, column]
    live = token < kv_starts[-1]
    return live, block, logical % capacity


@pytest.mark.parametrize("tokens,requests", [(96, 16), (288, 48)])
@pytest.mark.parametrize("main_columns", [8, 130])  # crosses a 128-lane chunk
def test_compressor_addresses_match_reference(tokens, requests, main_columns):
    inputs = _compressor_inputs(tokens, requests, main_columns=main_columns)
    rng = np.random.default_rng(1)
    main = rng.integers(0, 1000, (requests, main_columns)).astype(np.int32)
    main[::3, ::2] = -1  # exercise negative page-table entries
    index = rng.integers(0, 1000, (requests, main_columns // 2 + 1)).astype(np.int32)
    layout = cm.CompressorLayout(main_offset=16, main_stride=144)
    out = cm.compressor_addresses_packed(
        *inputs,
        jnp.asarray(main),
        jnp.asarray(index),
        total_records=640,
        layout=layout,
        interpret=True,
    )
    ref_state = _reference_compressor_state(
        *(np.asarray(x) for x in inputs), layout=layout, total_records=640
    )
    for got, want in zip(out[:6], ref_state, strict=True):
        np.testing.assert_array_equal(np.asarray(got), want)
    kv, positions = np.asarray(inputs[2]), np.asarray(inputs[3])
    valid = ref_state[1][:, 0] != 0
    live, block, slot = _reference_slots(kv, positions, main, 128, requests)
    rows = layout.main_offset + block * layout.main_stride + slot
    np.testing.assert_array_equal(
        np.asarray(out[6]), np.where(live & (block >= 0) & valid, rows, -1)
    )
    live, block, slot = _reference_slots(kv, positions, index, 256, requests)
    np.testing.assert_array_equal(
        np.asarray(out[7]), np.where(live, block * 256 + slot, -1)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens,requests", [(96, 16), (288, 48)])
def test_compressor_packed_kernels_tpu(tokens, requests):
    """Run real Mosaic-lowered compressor state & address kernels on TPU."""
    if jax.default_backend() != "tpu":
        pytest.skip("Mosaic-lowered decode preparation kernels require TPU")
    inputs = _compressor_inputs(tokens, requests, main_columns=130)
    rng = np.random.default_rng(tokens + 11)
    main = rng.integers(0, 1000, (requests, 130)).astype(np.int32)
    main[::3, ::2] = -1
    index = rng.integers(0, 1000, (requests, 66)).astype(np.int32)
    layout = cm.CompressorLayout(main_offset=16, main_stride=144)

    ref_state = _reference_compressor_state(
        *(np.asarray(x) for x in inputs), layout=layout, total_records=640
    )
    got_state = cm.compressor_state_packed(
        *inputs, total_records=640, layout=layout, interpret=False
    )
    for got, want in zip(got_state, ref_state, strict=True):
        np.testing.assert_array_equal(np.asarray(got), want)

    got_addr = cm.compressor_addresses_packed(
        *inputs,
        jnp.asarray(main),
        jnp.asarray(index),
        total_records=640,
        layout=layout,
        interpret=False,
    )
    for got, want in zip(got_addr[:6], ref_state, strict=True):
        np.testing.assert_array_equal(np.asarray(got), want)
    kv, positions = np.asarray(inputs[2]), np.asarray(inputs[3])
    valid = ref_state[1][:, 0] != 0
    live, block, slot = _reference_slots(kv, positions, main, 128, requests)
    rows = layout.main_offset + block * layout.main_stride + slot
    np.testing.assert_array_equal(
        np.asarray(got_addr[6]), np.where(live & (block >= 0) & valid, rows, -1)
    )
    live, block, slot = _reference_slots(kv, positions, index, 256, requests)
    np.testing.assert_array_equal(
        np.asarray(got_addr[7]), np.where(live, block * 256 + slot, -1)
    )
