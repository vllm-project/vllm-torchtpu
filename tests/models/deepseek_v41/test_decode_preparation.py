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
"""CPU guards and interpret-mode parity for decode preparation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.kernels import decode_preparation as prep
from vllm_torchtpu.models.deepseek_v41.kernels.preprocessing import (
    compress_rope,
)


class DispatchReached(Exception):
    pass


def stop(path):
    def reached(*args, **kwargs):
        raise DispatchReached(path)

    return reached


class _Warnings:
    """Records ``logger.warning_once`` calls (vLLM drops repeats per process)."""

    def __init__(self):
        self.calls = []

    def warning_once(self, message, *args):
        self.calls.append(message % args)


@pytest.fixture(autouse=True)
def warnings(monkeypatch):
    recorder = _Warnings()
    monkeypatch.setattr(prep, "logger", recorder)
    return recorder.calls


@pytest.fixture
def tpu(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(prep, "is_tpu7x", lambda: True)


BUCKETS = frozenset({96, 288})


def test_admit_reports_a_decode_sized_miss(tpu, warnings):
    assert prep.admit("r", tokens=288, buckets=BUCKETS)
    assert not warnings
    assert not prep.admit("r", tokens=128, buckets=BUCKETS)
    assert warnings == [
        "DSv4.1 decode fusion 'r' falls back: 128 is not a measured bucket [96, 288]"
    ]


def test_admit_prefill_sized_is_silent(tpu, warnings):
    assert not prep.admit("r", tokens=4096, buckets=BUCKETS)
    assert not warnings


def test_admit_reports_the_layout_problem(tpu, warnings):
    assert not prep.admit("r", "page size 32", tokens=288, buckets=BUCKETS)
    assert warnings == ["DSv4.1 decode fusion 'r' falls back: page size 32"]


def test_admit_report_false_is_silent(tpu, warnings):
    assert not prep.admit("r", tokens=128, buckets=BUCKETS, report=False)
    assert not warnings


def test_admit_cpu_and_other_chips_take_native(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert not prep.admit("r", tokens=288, buckets=BUCKETS)
    info = type("Info", (), {"chip_version": None})
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(prep.pltpu, "get_tpu_info", lambda: info)
    assert not prep.admit("r", tokens=288, buckets=BUCKETS)
    info.chip_version = prep.pltpu.ChipVersion.TPU_7X
    assert prep.admit("r", tokens=288, buckets=BUCKETS)


def test_admit_tuple_buckets(tpu):
    buckets = prep.MAIN_RECORD_BATCHES
    assert prep.admit("swa", tokens=(288, 48), buckets=buckets)
    assert not prep.admit("swa", tokens=(288, 16), buckets=buckets)
    assert not prep.admit("swa", tokens=(1024, 48), buckets=buckets)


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
    default = prep.DEFAULT_COMPRESSOR_LAYOUT
    assert prep.compressor_layout_problem(default) is None
    layout = prep.CompressorLayout(**{field: value})
    problem = prep.compressor_layout_problem(layout)
    assert problem is not None and f"{field}={value}" in problem
    assert layout.tag != default.tag


@pytest.mark.parametrize("state_capacity", [16, 32])
def test_compressor_layout_guard_compiles_fullgraph(state_capacity):
    """Dynamo must inspect a bound layout without a graph break at warmup."""
    import dataclasses

    import torch

    def guard(x):
        layout = dataclasses.replace(
            prep.DEFAULT_COMPRESSOR_LAYOUT, state_capacity=state_capacity
        )
        problem = prep.compressor_layout_problem(layout)
        return x + (1 if problem is None else 2)

    compiled = torch.compile(guard, backend="eager", fullgraph=True, dynamic=False)
    x = torch.zeros(2)
    expected = x + (1 if state_capacity == 16 else 2)
    torch.testing.assert_close(compiled(x), expected)
    torch.testing.assert_close(compiled(x), expected)


def _compressor_inputs(tokens=96, requests=16, columns=8, seed=0):
    """Random decode batch: some empty requests, padded tail tokens."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, 2 * tokens // requests, requests)
    lengths[0] = 0  # an empty request
    while lengths.sum() > tokens - 3:
        lengths[np.argmax(lengths)] -= 1
    starts = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    positions = np.zeros(tokens, np.int32)
    minimum = np.zeros(requests, np.int32)
    for r in range(requests):
        base = rng.integers(0, 500)
        positions[starts[r] : starts[r + 1]] = base + np.arange(lengths[r])
        if r % 3 == 1 and lengths[r]:
            minimum[r] = max(base - 5, 1)  # bounded replay window hits
    table = rng.integers(0, 40, (requests, columns)).astype(np.int32)
    return tuple(jnp.asarray(x) for x in (table, starts, starts, positions, minimum))


@pytest.mark.parametrize("change", ["table", "starts", "minimum", "dtype"])
def test_compressor_inputs_problem(change):
    table, starts, kv, positions, minimum = _compressor_inputs()
    assert prep.compressor_inputs_problem(table, starts, kv, positions, minimum) is None
    if change == "table":
        table = table[:-1]
    elif change == "starts":
        starts = starts[:-1]
    elif change == "minimum":
        minimum = minimum[:-1]
    else:
        positions = positions.astype(jnp.int16)
    assert prep.compressor_inputs_problem(table, starts, kv, positions, minimum)


def _reference_state(table, starts, kv_starts, positions, minimum, layout):
    """Per-token compressor ring flags and slots, written out row by row.

    A ratio-2 record closes at every odd position; positions inside a
    request's replay window (``minimum``) close no record. Each request's
    last ``state_capacity`` rows are stored in its ring page, and its first
    row reads the previous position from the ring.
    """
    table, starts, kv_starts, positions, minimum = map(
        np.asarray, (table, starts, kv_starts, positions, minimum)
    )
    cap, requests = layout.state_capacity, table.shape[0]

    def physical(slot):
        return layout.state_offset + slot // cap * layout.state_stride + slot % cap

    def request_of(row, boundaries):
        return min(int(np.sum(row >= boundaries[1:])), requests - 1)

    out = np.full((4, positions.size), -1, np.int64)
    for row, pos in enumerate(positions):
        r = request_of(row, starts)
        out[0, row] = has_prev = row != starts[r]
        start = minimum[request_of(row, kv_starts)]
        replay = start > 0 and start <= pos < start + layout.window
        out[1, row] = row < kv_starts[-1] and pos % 2 == 1 and not replay
        if row >= starts[-1]:
            continue
        block = table[r, 0]
        if row >= starts[r + 1] - cap:
            out[2, row] = physical(block * cap + pos % cap)
        if not has_prev:
            out[3, row] = physical(block * cap + (pos - 1) % cap)
    return tuple(jnp.asarray(x) for x in out.astype(np.int32))


@pytest.mark.parametrize(
    "tokens,requests,total", [(96, 16, 640), (192, 32, 640), (288, 48, 200)]
)
def test_compressor_state_packed_matches_native(tokens, requests, total):
    """Interpret-mode kernel equals native addresses + scatter compaction."""
    inputs = _compressor_inputs(tokens, requests)
    layout = prep.DEFAULT_COMPRESSOR_LAYOUT
    prev, valid, wp, wo, rp, ro = prep.compressor_state_packed(
        *inputs, total_records=total, interpret=True
    )
    n_prev, n_valid, write, read = _reference_state(*inputs, layout)
    np.testing.assert_array_equal(prev[:, 0], n_prev)
    np.testing.assert_array_equal(valid[:, 0], n_valid)
    for pairs, offsets, records in ((wp, wo, write), (rp, ro, read)):
        expected = compress_rope._compact(records, total, 1, tokens)  # CPU scatter
        np.testing.assert_array_equal(pairs, expected[0])
        np.testing.assert_array_equal(offsets, expected[1])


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
    inputs = _compressor_inputs(tokens, requests)
    rng = np.random.default_rng(1)
    main = rng.integers(0, 1000, (requests, main_columns)).astype(np.int32)
    index = rng.integers(0, 1000, (requests, main_columns // 2 + 1)).astype(np.int32)
    layout = prep.CompressorLayout(main_offset=16, main_stride=144)
    out = prep.compressor_addresses_packed(
        *inputs,
        jnp.asarray(main),
        jnp.asarray(index),
        total_records=640,
        layout=layout,
        interpret=True,
    )
    state = prep.compressor_state_packed(
        *inputs, total_records=640, layout=layout, interpret=True
    )
    for got, want in zip(out[:6], state, strict=True):
        np.testing.assert_array_equal(got, want)
    kv, positions = np.asarray(inputs[2]), np.asarray(inputs[3])
    valid = np.asarray(state[1][:, 0]) != 0
    live, block, slot = _reference_slots(kv, positions, main, 128, requests)
    rows = layout.main_offset + block * layout.main_stride + slot
    np.testing.assert_array_equal(out[6], np.where(live & valid, rows, -1))
    live, block, slot = _reference_slots(kv, positions, index, 256, requests)
    np.testing.assert_array_equal(out[7], np.where(live, block * 256 + slot, -1))


@pytest.mark.parametrize("tokens", sorted(prep.SWA_PACK_TOKENS))
@pytest.mark.parametrize("case", ["unique", "pairs", "invalid", "shuffled"])
def test_swa_word_pool_pack_matches_native(tokens, case):
    from vllm_torchtpu.models.deepseek_v41.kernels import paged_swa

    capacity, padded = 4096, -(-tokens // 256) * 256
    rng = np.random.default_rng(tokens)
    records = np.arange(64, 64 + 2 * tokens, 2, dtype=np.int32)
    if case == "pairs":
        records = 64 + np.arange(tokens, dtype=np.int32)
    elif case == "invalid":
        records[::5] = -1
        records[1::7] = 3  # null page
        records[2::11] = capacity
    elif case == "shuffled":
        records = 64 + rng.permutation(tokens).astype(np.int32)
    bits = rng.integers(0, 1 << 16, (tokens, 512), dtype=np.uint16)
    values = jnp.asarray(bits.view(jnp.bfloat16))
    records = jnp.asarray(records)

    fused = prep.swa_word_pool_pack(
        records, values, capacity=capacity, padded=padded, interpret=True
    )
    # Fused rows are segment-major (row j * padded + p); native rows are
    # pair-major (row 4 * p + j). The publisher writes each row independently
    # and reads row r's mask at r % padded, so expand the shared mask rows.
    assert fused[2].shape == (padded, 128)
    fused = (fused[0], fused[1], jnp.tile(fused[2], (4, 1)))
    fused = tuple(
        np.asarray(x).reshape(4, padded, -1).swapaxes(0, 1).reshape(4 * padded, -1)
        for x in fused
    )
    ids, words, masks = paged_swa._pack_native(records, values, capacity, 64)
    pad = 4 * padded - ids.size
    native = (
        jnp.pad(ids, (0, pad), constant_values=-1),
        jnp.pad(words, ((0, pad), (0, 0))),
        jnp.pad(masks, ((0, pad), (0, 0))),
    )
    keep = np.asarray(native[0]) >= 0
    np.testing.assert_array_equal(fused[0].reshape(-1), np.asarray(native[0]))
    for got, want in zip(fused[1:], native[1:]):
        np.testing.assert_array_equal(got[keep], np.asarray(want)[keep])


@pytest.mark.tpu_test
@pytest.mark.parametrize("chunks,rows", [(1, 256), (2, 12288)])
def test_unpack_cache_words_splits_low_and_high_halves(chunks, rows):
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel")
    rng = np.random.default_rng(rows)
    # Normal BF16 halves: NaN payloads and subnormals need not survive a cast.
    halves = rng.integers(0, 1 << 16, (2, chunks, rows, 128)).astype(np.uint32)
    exponent = rng.integers(1, 255, halves.shape).astype(np.uint32)
    halves = (halves & 0x807F) | (exponent << 7)
    words = (halves[0] | (halves[1] << 16)).view(np.int32)
    out = np.asarray(prep.unpack_cache_words(jnp.asarray(words))).view(np.uint16)
    expected = halves.astype(np.uint16).swapaxes(0, 1).reshape(2 * chunks, rows, 128)
    np.testing.assert_array_equal(out, expected)
