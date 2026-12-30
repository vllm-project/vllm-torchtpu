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
"""PromptTokenIds stands in for the prompt list on the executor-to-worker path."""

import pickle
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from vllm_torchtpu.executors.compact_prompts import (
    PromptTokenIds,
    compact_new_request_prompts,
)
from vllm_torchtpu.executors.tpu_multiproc_executor import TpuMultiprocExecutor

pytestmark = pytest.mark.cpu_test

PROMPT = [5, 129279, 0, 7, 7, 42, 100000, 3]


def _new_req(req_id, prompt):
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_ids=([1, 2],),
        num_computed_tokens=0,
        lora_request=None,
    )


def _sched_out(*new_reqs):
    return SchedulerOutput(
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={r.req_id: 4 for r in new_reqs},
        total_num_scheduled_tokens=4 * len(new_reqs),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def test_reads_like_the_list():
    ids = PromptTokenIds.from_list(PROMPT)
    assert len(ids) == len(PROMPT)
    assert ids == PROMPT
    assert list(ids) == PROMPT
    assert ids[1] == 129279 and isinstance(ids[1], int)
    assert ids[-1] == PROMPT[-1]
    assert ids[2:5] == PROMPT[2:5]
    assert ids != PROMPT[:-1]
    assert bool(ids) and not bool(PromptTokenIds.from_list([]))
    with pytest.raises(ValueError):
        np.asarray(ids)[0] = 1  # read-only, like the engine's own list


def test_numpy_row_assignment_matches_the_list():
    a = np.zeros((2, 16), dtype=np.int32)
    b = np.zeros((2, 16), dtype=np.int32)
    a[1, : len(PROMPT)] = PROMPT
    b[1, : len(PROMPT)] = PromptTokenIds.from_list(PROMPT)
    np.testing.assert_array_equal(a, b)


def test_pickles_as_bytes_and_round_trips():
    ids = PromptTokenIds.from_list(list(range(150_000)))
    raw = pickle.dumps(ids, protocol=pickle.HIGHEST_PROTOCOL)
    assert len(raw) < 4 * 150_000 + 256
    back = pickle.loads(raw)
    assert isinstance(back, PromptTokenIds) and back == ids


def test_out_of_band_buffer_is_copied_on_rebuild():
    ids = PromptTokenIds.from_list(PROMPT)
    oob = []
    raw = pickle.dumps(ids, protocol=5, buffer_callback=oob.append)
    ring = bytearray(oob[0].raw())  # stands in for a reused shm ring chunk
    back = pickle.loads(raw, buffers=[memoryview(ring)])
    ring[:] = bytes(len(ring))
    assert back == PROMPT


def test_array_protocol_copy_semantics():
    ids = PromptTokenIds.from_list(PROMPT)
    assert np.asarray(ids, dtype=np.int64).tolist() == PROMPT
    assert np.array(ids, copy=True).flags.writeable
    with pytest.raises(ValueError):
        np.asarray(ids, dtype=np.int64, copy=False)


def test_compacts_a_copy_and_leaves_the_engine_output_alone():
    so = _sched_out(_new_req("a", list(PROMPT)), _new_req("b", None))
    out = compact_new_request_prompts(so)
    assert out is not so
    assert isinstance(so.scheduled_new_reqs[0].prompt_token_ids, list)
    a, b = out.scheduled_new_reqs
    assert (
        isinstance(a.prompt_token_ids, PromptTokenIds) and a.prompt_token_ids == PROMPT
    )
    assert b.prompt_token_ids is None
    assert out.num_scheduled_tokens == so.num_scheduled_tokens


def test_no_new_requests_is_a_no_op():
    so = _sched_out()
    assert compact_new_request_prompts(so) is so


def test_input_batch_add_request_matches_the_list():
    rows = []
    for prompt in (list(PROMPT), PromptTokenIds.from_list(PROMPT)):
        batch = InputBatch(
            max_num_reqs=2,
            max_model_len=64,
            max_num_batched_tokens=64,
            device=torch.device("cpu"),
            vocab_size=129280,
            block_sizes=[16],
            kernel_block_sizes=[16],
            max_num_blocks_per_req=[4],
        )
        state = CachedRequestState(
            req_id="r",
            prompt_token_ids=prompt,
            prompt_embeds=None,
            prompt_is_token_ids=None,
            mm_features=[],
            sampling_params=SamplingParams(),
            pooling_params=None,
            generator=None,
            block_ids=([1],),
            num_computed_tokens=0,
            output_token_ids=[],
            lora_request=None,
        )
        idx = batch.add_request(state)
        assert state.num_prompt_tokens == len(PROMPT)
        rows.append(batch.token_ids_cpu[idx].copy())
    np.testing.assert_array_equal(rows[0], rows[1])


def test_executor_sends_the_compacted_output():
    executor = TpuMultiprocExecutor.__new__(TpuMultiprocExecutor)
    so = _sched_out(_new_req("a", list(PROMPT)))
    with patch.object(MultiprocExecutor, "execute_model", return_value="f") as sup:
        assert executor.execute_model(so, non_block=True) == "f"
    sent = sup.call_args.args[0]
    assert isinstance(sent.scheduled_new_reqs[0].prompt_token_ids, PromptTokenIds)
    assert sup.call_args.kwargs == {"non_block": True}
