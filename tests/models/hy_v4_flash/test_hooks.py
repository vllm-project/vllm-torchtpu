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
"""Hy4-Flash runner hooks: where each token's older Engram ids are, and
the compile cache key."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.hy_v4_flash.hooks import (
    engram_sources,
    kv_cache_tensor_count,
    register_cache_key,
)
from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import EngramStaging

LAYOUT = EngramStaging(max_tokens=8, max_reqs=4, orders=2)


def _tokens(staging, layout):
    """`[max_tokens, orders + 1]`: each token's sources, then live."""
    return staging[: layout.lookback].reshape(layout.orders + 1, -1).T


def _runner(token_ids, start, query_start_loc, positions):
    return SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=token_ids.shape[0], token_ids_cpu=token_ids
        ),
        chunk_start_index=start,
        query_start_loc_np=np.array(query_start_loc, dtype=np.int32),
        positions_np=np.array(positions, dtype=np.int64),
    )


def _older_ids(staging, layout, input_ids):
    """The ids the hash kernel reads at each token's `p-1, p-2`."""
    tokens = _tokens(staging, layout)
    pool = np.concatenate([input_ids, staging[layout.lookback : layout.requests]])
    sources = tokens[: len(input_ids), : layout.orders]
    return np.where(sources >= 0, pool[np.maximum(sources, 0)], -1)


def test_sources_give_each_token_its_older_ids():
    """Four requests; the chunk starts at row 1: a 3-token prefill
    continuation of row 1 (positions 4..6), a decode of row 2 (position 1),
    then row 3 unscheduled and 2 padding tokens. The ids are those of
    `input_ids` and of each request's lookback."""
    token_ids = np.arange(4 * 10, dtype=np.int64).reshape(4, 10) + 100
    runner = _runner(token_ids, 1, [0, 3, 4, 4, 4], [4, 5, 6, 1, 0, 0, 0, 0])
    num_tokens = 6
    staging = np.full(LAYOUT.size, 99, dtype=np.int32)

    engram_sources(runner, num_tokens, LAYOUT, staging)

    tokens = _tokens(staging, LAYOUT)
    np.testing.assert_array_equal(tokens[:num_tokens, 2], [1, 1, 1, 1, 0, 0])
    input_ids = np.array([114, 115, 116, 121, 0, 0])
    np.testing.assert_array_equal(
        _older_ids(staging, LAYOUT, input_ids),
        [[113, 112], [114, 113], [115, 114], [120, -1], [-1, -1], [-1, -1]],
    )
    requests = staging[LAYOUT.requests : LAYOUT.num_reqs].reshape(2, -1)
    np.testing.assert_array_equal(requests, [[0, 3, 4, 0], [3, 1, 0, 0]])
    assert staging[LAYOUT.num_reqs] == 3


def test_sources_without_chunk_are_dead():
    token_ids = np.zeros((1, 1), dtype=np.int64)
    runner = _runner(token_ids, None, [0], [])
    runner.input_batch.num_reqs = 0
    staging = np.ones(LAYOUT.size, dtype=np.int32)
    engram_sources(runner, 4, LAYOUT, staging)
    tokens = _tokens(staging, LAYOUT)
    assert not tokens[:4, 2].any() and (tokens[:4, :2] == -1).all()
    assert (staging[LAYOUT.lookback : LAYOUT.requests] == -1).all()
    assert not staging[LAYOUT.requests : LAYOUT.carry].any()


def test_cache_key_covers_the_parameter_banks(monkeypatch):
    monkeypatch.setattr(tpu_compiler, "_MODEL_CACHE_KEY_PATHS", {})
    monkeypatch.setattr(tpu_compiler, "_MODEL_ENV_FACTORS", {})
    monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
    register_cache_key()
    # Again, as each runner does: a no-op.
    register_cache_key()
    assert tpu_compiler._MODEL_CACHE_KEY_PATHS == {
        "hy_v4_flash": ("vllm_torchtpu/models/hy_v4_flash/param_bank.py",)
    }


def _windows_runner(batch, query_start_loc, positions, pre):
    return SimpleNamespace(
        input_batch=batch,
        chunk_start_index=0,
        query_start_loc_np=np.array(query_start_loc, dtype=np.int32),
        positions_np=np.array(positions + [0] * (12 - len(positions))),
        _pre_async_results=pre,
        _async_spec_source_rows=lambda: 4,
    )


def test_windows_stage_which_requests_continue_a_window():
    """a verified a 3-token window and b a 2-token prompt chunk: both carry
    into their next chunks; c's 4-token chunk does not. A step without the
    last step's rejected counts carries nothing."""
    from vllm_torchtpu.models.hy_v4_flash import hooks

    layout = EngramStaging(max_tokens=12, max_reqs=4, orders=2)
    windows = hooks.VerifyWindows.__new__(hooks.VerifyWindows)
    windows.width, windows._rows = 3, {}
    batch = SimpleNamespace(num_reqs=3, req_ids=["a", "b", "c"])
    staging = np.zeros(layout.size, dtype=np.int32)
    fields = staging[layout.carry :].reshape(-1, layout.max_reqs)
    pre = SimpleNamespace(
        spec_decode_num_rejected_tokens=object(),
        req_id_to_index_copy={"a": 1, "b": 2, "c": 3},
    )

    windows.stage(_windows_runner(batch, [0, 3, 5, 9], [], None), layout, staging)
    assert not fields.any()

    # b and a swap rows.
    batch.req_ids = ["b", "a", "c"]
    windows.stage(_windows_runner(batch, [0, 3, 6, 9], [], pre), layout, staging)
    np.testing.assert_array_equal(fields[0], [1, 1, 0, 0])
    np.testing.assert_array_equal(fields[1, :2], [1, 0])
    np.testing.assert_array_equal(fields[2, :2], [2, 1])
    np.testing.assert_array_equal(fields[3, :2], [1, 2])

    pre.spec_decode_num_rejected_tokens = None
    windows.stage(_windows_runner(batch, [0, 3, 6, 9], [], pre), layout, staging)
    assert not fields.any()


@pytest.mark.tpu_test
@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_verify_windows_carry_the_ids_before_the_next_chunk(accepted):
    """Request a verifies [t5, d1, d2] at positions 5..7 after a lookback
    [t4, t3]; its next window starts `accepted + 1` later, after ids the
    host does not have yet. b's prompt ends with a 2-token chunk: the carry
    reproduces the host's ids. c's 4-token chunk is longer than a window:
    its next lookback is the host's."""
    from vllm_torchtpu.models.hy_v4_flash import hooks

    layout = EngramStaging(max_tokens=12, max_reqs=4, orders=2)
    t = {i: 100 + i for i in range(10)}
    d1, d2 = 201, 202
    windows = hooks.VerifyWindows(3, layout)
    batch = SimpleNamespace(num_reqs=3, req_ids=["a", "b", "c"])

    def step(query_start_loc, positions, pre, lookbacks, input_ids):
        runner = _windows_runner(batch, query_start_loc, positions, pre)
        staging = np.zeros(layout.size, dtype=np.int32)
        staging[layout.lookback : layout.requests] = np.array(
            lookbacks + [[-1, -1]], dtype=np.int32
        ).reshape(-1)
        # As `engram_sources` stages them: each chunk's first token, and
        # the requests.
        staging[layout.requests : layout.requests + 3] = query_start_loc[:3]
        staging[layout.num_reqs] = 3
        windows.stage(runner, layout, staging)
        inputs = torch.from_numpy(staging).to("tpu")
        ids = torch.tensor(input_ids + [0] * (12 - len(input_ids))).to("tpu")
        windows.step(runner, inputs, layout, ids)
        return inputs.cpu().numpy()[layout.lookback : layout.requests].reshape(-1, 2)

    # Step 1: a's window at 5..7, b's chunk at 2..3, c's at 0..3.
    step(
        [0, 3, 5, 9],
        [5, 6, 7, 2, 3, 0, 1, 2, 3],
        None,
        [[t[4], t[3]], [t[1], t[0]], [-1, -1]],
        [t[5], d1, d2, 50, 51, 60, 61, 62, 63],
    )
    # Step 2: the host, a step behind, positions a's window as if it kept
    # every draft and stages what it has; b and c start their windows.
    pre = SimpleNamespace(
        spec_decode_num_rejected_tokens=torch.tensor(
            [7, 2 - accepted, 0, 7], dtype=torch.int32
        ).to("tpu"),
        req_id_to_index_copy={"a": 1, "b": 2, "c": 3},
    )
    got = step(
        [0, 3, 6, 9],
        [8, 9, 10, 4, 5, 6, 4, 5, 6],
        pre,
        [[-5, -5], [-5, -5], [63, 62]],
        [],
    )

    want = {0: [t[5], t[4]], 1: [d1, t[5]], 2: [d2, d1]}[accepted]
    assert got[:3].tolist() == [want, [51, 50], [63, 62]]


def _layers(types):
    return SimpleNamespace(
        layer_types=types, is_window_layer=lambda i: types[i] == "sliding_attention"
    )


@pytest.mark.parametrize(
    ("window", "sparse", "arrays"),
    # The checkpoint's 30 window and 12 DSA layers: vLLM groups them by 12.
    # 13 and 12 differ by less than 1.5 times, so the group takes 13.
    [(30, 12, 12), (12, 13, 13), (4, 4, 4)],
)
def test_window_kv_blocks_span_one_group(window, sparse, arrays):
    config = _layers(["sliding_attention"] * window + ["sparse"] * sparse)
    assert kv_cache_tensor_count(config, window_kv=True) == arrays
    assert kv_cache_tensor_count(config, window_kv=False) == window + sparse


def test_hooks_give_the_pallas_all_reduce():
    # The runner installs it at load (`ModelHooks.get_model_all_reduce`).
    from vllm_torchtpu.models.hy_v4_flash.all_reduce import PallasAllReduce
    from vllm_torchtpu.models.hy_v4_flash.hooks import HYV4FlashHooks

    assert isinstance(HYV4FlashHooks().get_model_all_reduce(None), PallasAllReduce)
