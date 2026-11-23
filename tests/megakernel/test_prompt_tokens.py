# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""A new request's prompt tokens reach the workers as one int32 buffer that
reads as the list vLLM passes."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from vllm_torchtpu.megakernel import backend, prompt_tokens
from vllm_torchtpu.megakernel.prompt_tokens import PromptTokens

pytestmark = pytest.mark.cpu_test

IDS = [7, 163839, 0, 42, 5]


def _tokens(ids=IDS) -> PromptTokens:
    return PromptTokens(np.asarray(ids, dtype=np.int32))


def test_prompt_tokens_read_as_the_list():
    tokens = _tokens()
    assert len(tokens) == len(IDS)
    assert tokens == IDS and list(tokens) == IDS and tokens != IDS[:-1]
    assert tokens[1] == 163839 and type(tokens[1]) is int
    assert tokens[-1] == 5 and tokens[1:3] == [163839, 0]
    assert type(tokens[1:3]) is list
    assert 42 in tokens and tokens.index(42) == 3
    assert tokens + [9] == [*IDS, 9] and [9] + tokens == [9, *IDS]
    with pytest.raises(IndexError):
        tokens[len(IDS)]


def test_prompt_tokens_copy_and_pickle_as_one_buffer():
    tokens = _tokens()
    row = np.zeros((2, 8), dtype=np.int32)
    row[1, : len(tokens)] = tokens
    assert row[1].tolist() == [*IDS, 0, 0, 0]
    assert torch.tensor(tokens).tolist() == IDS
    restored = pickle.loads(pickle.dumps(tokens, protocol=pickle.HIGHEST_PROTOCOL))
    assert type(restored) is PromptTokens and restored == IDS
    # One buffer: far below a pickled list of as many ints.
    long = list(range(100_000, 200_000))
    as_list = len(pickle.dumps(long, protocol=pickle.HIGHEST_PROTOCOL))
    as_tokens = len(pickle.dumps(_tokens(long), protocol=pickle.HIGHEST_PROTOCOL))
    assert as_tokens < 4 * len(long) + 512 < as_list


def test_worker_request_state_takes_prompt_tokens():
    state = CachedRequestState(
        req_id="r",
        prompt_token_ids=_tokens(),
        mm_features=[],
        sampling_params=SamplingParams(),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=0,
        output_token_ids=[11],
    )
    assert state.num_prompt_tokens == len(IDS) and state.num_tokens == len(IDS) + 1
    assert state.get_token_id(1) == 163839 and state.get_token_id(len(IDS)) == 11


def test_worker_token_rows_take_prompt_tokens():
    batch = InputBatch(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=32,
        device=torch.device("cpu"),
        vocab_size=163840,
        block_sizes=[16],
        max_num_blocks_per_req=[4],
        num_spec_tokens=0,
    )
    for req_id, prompt in (("list", list(IDS)), ("buffer", _tokens())):
        batch.add_request(
            CachedRequestState(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=[],
                sampling_params=SamplingParams(),
                generator=None,
                block_ids=([0],),
                num_computed_tokens=0,
                output_token_ids=[11],
            )
        )
    rows = batch.token_ids_cpu[:2, : len(IDS) + 2].tolist()
    assert rows[0] == rows[1] == [*IDS, 11, 0]
    assert batch.num_prompt_tokens[:2].tolist() == [len(IDS)] * 2


def _request(ids=IDS):
    return SimpleNamespace(request_id="r", prompt_token_ids=list(ids))


def test_tokens_of_a_request_follow_its_prompt_list():
    request = _request()
    prompt_tokens.attach(request)
    first = prompt_tokens.tokens_of(request)
    assert first == IDS
    assert prompt_tokens.tokens_of(request)._ids is first._ids  # converted once
    # The connector drops the last prompt token of a prefill request.
    request.prompt_token_ids.pop()
    assert prompt_tokens.tokens_of(request) == IDS[:-1]
    # A session's next turn extends the prompt.
    request.prompt_token_ids.extend([1, 2, 3])
    assert prompt_tokens.tokens_of(request) == [*IDS[:-1], 1, 2, 3]
    # A request that was never attached converts when first scheduled.
    assert prompt_tokens.tokens_of(_request([4, 5])) == [4, 5]
    assert prompt_tokens.tokens_of(SimpleNamespace(prompt_token_ids=None)) is None
    # A prompt longer than one conversion chunk.
    long = [i % 163840 for i in range(2 * prompt_tokens._CHUNK + 3)]
    assert prompt_tokens.tokens_of(_request(long)) == long


def _new_request_data(request) -> NewRequestData:
    return NewRequestData(
        req_id=request.request_id,
        prompt_token_ids=request.prompt_token_ids,
        mm_features=[],
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_ids=([0],),
        num_computed_tokens=0,
        lora_request=None,
    )


@pytest.mark.parametrize("role", ["decode", "prefill", None])
def test_scheduler_sends_new_requests_prompt_tokens_as_a_buffer(monkeypatch, role):
    request = _request()
    gone = SimpleNamespace(request_id="gone", prompt_token_ids=[1, 2])
    output = SimpleNamespace(
        scheduled_new_reqs=[_new_request_data(request), _new_request_data(gone)]
    )
    monkeypatch.setattr(Scheduler, "schedule", lambda self, *a, **k: output)
    monkeypatch.setattr(
        EngineCore, "preprocess_add_request", lambda self, raw: (raw, 0)
    )
    monkeypatch.setattr(backend, "role", lambda vllm_config: role)
    prompt_tokens.install()
    prompt_tokens.install()  # idempotent

    config = SimpleNamespace()
    assert EngineCore.preprocess_add_request(
        SimpleNamespace(vllm_config=config), request
    ) == (request, 0)
    scheduler = SimpleNamespace(vllm_config=config, requests={"r": request})
    assert Scheduler.schedule(scheduler) is output
    sent, other = output.scheduled_new_reqs
    assert sent.prompt_token_ids == IDS and other.prompt_token_ids == [1, 2]
    assert type(other.prompt_token_ids) is list  # no longer the scheduler's
    if role is None:
        assert sent.prompt_token_ids is request.prompt_token_ids
    else:
        assert type(sent.prompt_token_ids) is PromptTokens
        assert (
            request.prompt_token_ids == IDS and type(request.prompt_token_ids) is list
        )
