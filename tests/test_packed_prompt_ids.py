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
"""Packed int32 prompt ids must reach the worker's
InputBatch exactly as the list would, through the same pickling as
vLLM's shm MessageQueue."""

import copyreg
import io
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.distributed.device_communicators.shm_broadcast import _reduce_tensor
from vllm.v1.core.sched.output import NewRequestData

from vllm_torchtpu.core import prefix_aware_scheduler
from vllm_torchtpu.core.packed_ids import (
    PackedPromptIds,
    pack_new_request_prompt_ids,
    pack_prompt_ids,
)
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
    CachedRequestState,
    InputBatch,
)


def _mq_roundtrip(obj):
    """Pickle like vLLM 0.33's MessageQueue.enqueue and dequeue.

    Without a tensor arena, which diverts only torch tensors: buffers under
    1 MiB inline, larger ones out of band, and torch tensors reduced to
    buffers.
    """
    oob = []

    def oob_callback(buf):
        raw = buf.raw()
        if len(raw) < 1024 * 1024:
            return True
        oob.append(raw)
        return False

    dispatch_table = dict(copyreg.dispatch_table)
    dispatch_table[torch.Tensor] = _reduce_tensor
    with io.BytesIO() as bio:
        p = pickle.Pickler(
            bio, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=oob_callback
        )
        p.dispatch_table = dispatch_table
        p.dump(obj)
        data = bio.getvalue()
    return pickle.loads(data, buffers=oob), data, oob


def _new_req(ids, req_kwargs=None, prefill_token_ids=None, **sp_kwargs):
    # Without output tokens, NewRequestData.from_request passes the prompt
    # list object itself as prefill_token_ids (vLLM 0.34's
    # Request.prefill_token_ids).
    return NewRequestData(
        req_id="r",
        prompt_token_ids=ids,
        mm_features=[],
        sampling_params=SamplingParams(max_tokens=8, **sp_kwargs),
        pooling_params=None,
        block_ids=([1, 2],),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=ids if prefill_token_ids is None else prefill_token_ids,
        **(req_kwargs or {}),
    )


@pytest.mark.parametrize("n", [1024, 94_000, 262_143, 300_000])
def test_roundtrip_is_exact_inline_and_plain(n):
    rng = random.Random(n)
    ids = [rng.randrange(248_077) for _ in range(n)]
    so = SimpleNamespace(scheduled_new_reqs=[_new_req(list(ids))])
    assert pack_new_request_prompt_ids(so) == n
    assert isinstance(so.scheduled_new_reqs[0].prompt_token_ids, PackedPromptIds)
    out, data, oob = _mq_roundtrip(so.scheduled_new_reqs[0])
    assert not oob  # bytes are always inline: never aliases the shm ring
    got = out.prompt_token_ids
    assert type(got) is np.ndarray and got.dtype == np.int32
    assert not got.flags.writeable
    assert got.tolist() == ids
    # The prefill ids are the same array, so the ids travel once.
    assert out.prefill_token_ids is got
    assert len(data) < 4 * n + 4096
    assert out.prompt_len == n


def test_a_resumed_request_keeps_its_prefill_list():
    """A request resumed from preemption has its output tokens after the
    prompt in a separate prefill list; only the prompt ids are packed, and the
    worker still reads the output tokens from the prefill list."""
    ids = list(range(5000))
    prefill = ids + [7, 8, 9]
    req = _new_req(list(ids), prefill_token_ids=prefill)
    so = SimpleNamespace(scheduled_new_reqs=[req])
    assert pack_new_request_prompt_ids(so) == len(ids)
    assert isinstance(req.prompt_token_ids, PackedPromptIds)
    assert req.prefill_token_ids is prefill
    out, _, _ = _mq_roundtrip(req)
    assert out.prompt_token_ids.tolist() == ids
    # GPUModelRunner._update_states' read of the output tokens.
    assert list(out.prefill_token_ids[out.prompt_len :]) == [7, 8, 9]


def test_list_pickle_baseline_is_larger():
    ids = list(range(100_000, 194_000))
    _, d_list, _ = _mq_roundtrip(_new_req(list(ids)))
    _, d_packed, _ = _mq_roundtrip(_new_req(pack_prompt_ids(ids)))
    assert len(d_packed) < len(d_list)


def test_worker_input_batch_identical(monkeypatch):
    import vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch as gib

    # CPU-only test host: no pinned-memory allocator.
    monkeypatch.setattr(gib, "PIN_MEMORY", False, raising=False)
    rng = random.Random(1)
    n = 94_000
    ids = [rng.randrange(248_077) for _ in range(n)]
    packed, _, _ = _mq_roundtrip(pack_prompt_ids(ids))
    rows = []
    for prompt in (list(ids), packed):
        ib = InputBatch(
            max_num_reqs=2,
            max_model_len=131_072,
            max_num_batched_tokens=8192,
            device=torch.device("cpu"),
            vocab_size=248_077,
            block_sizes=[256],
            max_num_blocks_per_req=[512],
        )
        st = CachedRequestState(
            req_id="r",
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=SamplingParams(max_tokens=8),
            generator=None,
            block_ids=([1, 2, 3],),
            num_computed_tokens=0,
            output_token_ids=[7, 8],
        )
        assert st.num_prompt_tokens == n and st.num_tokens == n + 2
        assert [int(st.get_token_id(i)) for i in (0, 1, n - 1, n, n + 1, n + 2)] == [
            ids[0],
            ids[1],
            ids[-1],
            7,
            8,
            -1,
        ]
        idx = ib.add_request(st)
        rows.append(
            (
                ib.token_ids_cpu[idx, : n + 2].copy(),
                int(ib.num_prompt_tokens[idx]),
                int(ib.num_tokens_no_spec[idx]),
                ib.is_token_ids[idx, : n + 2].copy(),
            )
        )
    assert np.array_equal(rows[0][0], rows[1][0])
    assert rows[0][1:3] == rows[1][1:3]
    assert np.array_equal(rows[0][3], rows[1][3])


def test_exclusions_and_small_prompts():
    ids = list(range(5000))
    cases = [
        _new_req(list(ids), thinking_token_budget=16),
        _new_req(list(ids), prompt_logprobs=1),
        _new_req(list(ids), extra_args={"x": 1}),
        _new_req(list(range(100))),
    ]
    mm = _new_req(list(ids))
    mm.mm_features = [object()]
    cases.append(mm)
    so = SimpleNamespace(scheduled_new_reqs=cases)
    assert pack_new_request_prompt_ids(so) == 0
    assert all(type(r.prompt_token_ids) is list for r in cases)
    assert pack_prompt_ids([1, 2**40]) is None


@pytest.mark.parametrize(
    "req_kwargs",
    [
        {"prompt_embeds": torch.zeros(5000, 8)},
        {"prompt_is_token_ids": [True] * 5000},
    ],
    ids=["prompt_embeds", "prompt_is_token_ids"],
)
def test_prompt_embeds_and_mixed_inputs_keep_the_list(req_kwargs):
    """The exclusions read vLLM's own NewRequestData fields: the request is
    built through its constructor, so a renamed field fails here instead of
    letting an embeds request be packed."""
    req = _new_req(list(range(5000)), req_kwargs)
    so = SimpleNamespace(scheduled_new_reqs=[req])
    assert pack_new_request_prompt_ids(so) == 0
    assert type(req.prompt_token_ids) is list


# The vLLM fields the packing reads: NewRequestData's, its SamplingParams'
# and SchedulerOutput's list of new requests.
_REQUEST_FIELDS = (
    "prompt_token_ids",
    "prefill_token_ids",
    "mm_features",
    "prompt_embeds",
    "prompt_is_token_ids",
    "sampling_params",
)
_SAMPLING_FIELDS = ("thinking_token_budget", "prompt_logprobs", "extra_args")


def _output_without(field):
    """A step with one long text request, where ``field`` is missing as if
    vLLM had renamed it."""
    if field == "scheduled_new_reqs":
        return SimpleNamespace()
    fields = dict(vars(_new_req(list(range(5000)))))
    sampling = dict.fromkeys(_SAMPLING_FIELDS)
    sampling.pop(field, None)
    fields["sampling_params"] = SimpleNamespace(**sampling)
    fields.pop(field, None)
    return SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(**fields)])


@pytest.mark.parametrize(
    "field", (*_REQUEST_FIELDS, *_SAMPLING_FIELDS, "scheduled_new_reqs")
)
def test_a_renamed_vllm_field_turns_packing_off(field):
    """The packing reads vLLM's fields directly, so a renamed one raises, and
    the scheduler then stops packing and leaves the ids as lists; it never
    packs a request the missing field would have excluded."""
    with pytest.raises(AttributeError):
        pack_new_request_prompt_ids(_output_without(field))
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    so = _output_without(field)
    s._maybe_pack_prompt_ids(so)
    assert s._pack_ids is False
    for req in getattr(so, "scheduled_new_reqs", ()):
        assert type(getattr(req, "prompt_token_ids", [])) is list


def test_scheduler_hook_packs():
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    so = SimpleNamespace(scheduled_new_reqs=[_new_req(list(range(4096)))])
    s._maybe_pack_prompt_ids(so)
    assert isinstance(so.scheduled_new_reqs[0].prompt_token_ids, PackedPromptIds)


def test_failed_pack_turns_packing_off(monkeypatch):
    """A pack that raises leaves the ids as lists and is never tried again by
    that scheduler."""
    calls = []

    def broken(scheduler_output, min_len):
        calls.append(scheduler_output)
        raise RuntimeError("simulated packing failure")

    monkeypatch.setattr(prefix_aware_scheduler, "pack_new_request_prompt_ids", broken)
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    so = SimpleNamespace(scheduled_new_reqs=[_new_req(list(range(4096)))])
    s._maybe_pack_prompt_ids(so)
    assert s._pack_ids is False
    assert type(so.scheduled_new_reqs[0].prompt_token_ids) is list
    so2 = SimpleNamespace(scheduled_new_reqs=[_new_req(list(range(4096)))])
    s._maybe_pack_prompt_ids(so2)
    assert type(so2.scheduled_new_reqs[0].prompt_token_ids) is list
    assert len(calls) == 1
