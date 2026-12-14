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
"""``TPUModelRunnerV2``: the step-code methods it overrides, and
``TPUModelRunner``'s async step code running on Model Runner V2 state."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from v2_runner_test_utils import make_runner, new_request, run_step
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

from vllm_torchtpu.runner.tpu_runner import gather_token_ids
from vllm_torchtpu.runner.v2.model_runner import TPUModelRunnerV2


@pytest.fixture
def runner() -> TPUModelRunnerV2:
    return make_runner(TPUModelRunnerV2)


def _row(runner, req_id):
    return runner.req_states.req_id_to_index[req_id]


def test_step_code_token_gather_reads_each_request_row(runner):
    run_step(runner, new=[new_request("a", [1, 2, 3]), new_request("b", [6, 7])])
    assert runner.input_batch.req_ids == ["b", "a"]
    out = torch.zeros(5, dtype=torch.int32)

    # Two tokens of batch position 0 ("b"), three of position 1 ("a").
    gather_token_ids(
        runner.input_batch, np.array([0, 0, 1, 1, 1]), np.array([0, 1, 0, 1, 2]), out
    )

    assert out.tolist() == [6, 7, 1, 2, 3]


def test_block_tables_are_rebuilt_for_the_kv_cache_groups(runner):
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["layer.0"], kv_cache_spec=spec)]
    )
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1)
    )

    runner._reinitialize_block_tables(kv_cache_config, kernel_block_sizes=[4])

    table = runner.block_tables[0]
    assert runner.input_batch.block_table is runner.block_tables
    assert table.block_size == 4
    assert table.blocks_per_kv_block == 4
    # ceil(32 tokens / 16) manager blocks, four kernel blocks each.
    assert table.max_num_blocks_per_req == 8


def test_block_tables_are_not_rebuilt_while_requests_run(runner):
    run_step(runner, new=[new_request("a", [1, 2])])
    with pytest.raises(RuntimeError, match="hold requests"):
        runner._reinitialize_block_tables(MagicMock(), kernel_block_sizes=[16])


def _sampled(runner, tokens_by_req):
    """Run the step code that follows sampling under async scheduling: add a
    placeholder per request, and keep the device results as the previous
    step's, with ``tokens_by_req`` as what the device sampled."""
    batch = runner.input_batch
    req_ids = list(batch.req_ids)
    request_seq_lens = [
        (i, runner.requests[req_id], 0, req_id) for i, req_id in enumerate(req_ids)
    ]
    index_copy = runner._update_placeholder(
        [], request_seq_lens, {i: i for i in range(len(req_ids))}
    )
    sampled = torch.tensor([[tokens_by_req[r]] for r in req_ids], dtype=torch.int32)
    runner._pre_async_results = SimpleNamespace(
        req_ids=req_ids,
        request_seq_lens=request_seq_lens,
        discard_sampled_tokens_req_indices=[],
        num_draft_per_req=None,
        req_id_to_index_copy=index_copy,
        wait_for_copy=lambda: sampled,
    )


def test_async_placeholder_is_settled_in_the_row_of_a_request_still_in_batch(runner):
    run_step(runner, new=[new_request("a", [1, 2]), new_request("b", [3])])
    _sampled(runner, {"a": 41, "b": 42})
    assert runner.requests["a"].output_token_ids == [0]

    # Both requests decode again; the previous step's tokens arrive.
    run_step(runner, cached=[("a", 2, 1), ("b", 1, 1)])
    runner._modify_prev_results()

    assert runner.requests["a"].output_token_ids == [41]
    assert runner.requests["b"].output_token_ids == [42]
    for req_id, tokens in (("a", [1, 2, 41]), ("b", [3, 42])):
        row = _row(runner, req_id)
        n = len(tokens)
        assert runner.req_states.all_token_ids_np[row, :n].tolist() == tokens
        assert runner.req_states.total_len_np[row] == n


def test_async_placeholder_of_a_request_left_out_reaches_its_row_on_return(runner):
    run_step(runner, new=[new_request("a", [1, 2])])
    _sampled(runner, {"a": 41})

    # A step that schedules nothing: the token is settled in the record only,
    # because "a" is not in the batch.
    run_step(runner)
    runner._modify_prev_results()
    runner._pre_async_results = None
    row = _row(runner, "a")
    assert runner.requests["a"].output_token_ids == [41]
    assert runner.req_states.all_token_ids_np[row, 2] == 0

    run_step(runner, cached=[("a", 2, 1)])

    assert runner.req_states.all_token_ids_np[row, :3].tolist() == [1, 2, 41]
    assert runner.req_states.total_len_np[row] == 3
    assert runner.input_batch.num_tokens_no_spec[0] == 3
