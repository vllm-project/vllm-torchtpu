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
"""compact_new_req_tokens: new requests' prompt ids travel to the workers
as int32 arrays. Off, nothing is patched; on, the worker sees the same token
values (pickled through the scheduler-output path) and fills the same
InputBatch row.
"""

import io
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from model_features_test_utils import turn_on
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.engine.core import EngineCore

from vllm_torchtpu import model_features
from vllm_torchtpu.core import compact_prompt_tokens as cpt
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import CachedRequestState

_PATCHED = (
    (EngineCore, "preprocess_add_request"),
    (NewRequestData, "from_request"),
    (CachedRequestState, "get_token_id"),
)


@pytest.fixture
def restore_classes():
    saved = [(cls, name, cls.__dict__[name]) for cls, name in _PATCHED]
    yield
    for cls, name, orig in saved:
        setattr(cls, name, orig)


class _Request(SimpleNamespace):
    """Stand-in for the fields `NewRequestData.from_request` reads (weakref-able
    and hashed by identity like vLLM's `Request`)."""

    __hash__ = object.__hash__


def _request(ids, num_computed=0):
    return _Request(
        request_id="r0",
        prompt_token_ids=ids,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        num_computed_tokens=num_computed,
        lora_request=None,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        replay_start=0,
    )


def _shm_roundtrip(obj):
    """Pickle like shm_broadcast.MessageQueue: protocol 5, >=1 MiB out of band."""
    oob = []

    def cb(buf):
        raw = buf.raw()
        if len(raw) < 1024 * 1024:
            return True
        oob.append(raw)
        return False

    bio = io.BytesIO()
    pickle.Pickler(bio, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=cb).dump(obj)
    return pickle.loads(bio.getvalue(), buffers=[bytearray(b) for b in oob]), len(oob)


def test_off_patches_nothing(monkeypatch, restore_classes):
    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    before = [cls.__dict__[name] for cls, name in _PATCHED]
    assert cpt.install_compact_prompt_tokens() is False
    assert [cls.__dict__[name] for cls, name in _PATCHED] == before
    ids = list(range(10000))
    data = NewRequestData.from_request(_request(ids), ([1, 2],), [])
    assert data.prompt_token_ids is ids


def test_on_sends_int32_array_with_same_values(monkeypatch, restore_classes):
    turn_on(monkeypatch, compact_new_req_tokens=True, compact_new_req_tokens_min=4096)
    assert cpt.install_compact_prompt_tokens() is True
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 200_064, size=300_000).tolist()
    req = _request(ids, num_computed=290_000)
    cpt._ARRAYS[req] = cpt.to_compact(ids, 4096)
    data = NewRequestData.from_request(req, ([7, 8, 9],), [])
    assert isinstance(data.prompt_token_ids, np.ndarray)
    assert data.prompt_token_ids.dtype == np.int32
    assert data.block_ids == ([7, 8, 9],) and data.num_computed_tokens == 290_000

    got, n_oob = _shm_roundtrip(data)
    assert n_oob == 1  # 1.2 MB of ids: one out-of-band buffer
    assert got.prompt_token_ids.tolist() == ids

    # Worker side: the InputBatch row fill and get_token_id see the same ids.
    row_list = np.zeros(400_000, dtype=np.int32)
    row_arr = np.zeros(400_000, dtype=np.int32)
    row_list[: len(ids)] = ids
    row_arr[: len(ids)] = got.prompt_token_ids
    assert np.array_equal(row_list, row_arr)
    state = CachedRequestState(
        req_id="r0",
        prompt_token_ids=got.prompt_token_ids,
        mm_features=[],
        sampling_params=None,
        generator=None,
        block_ids=([7, 8, 9],),
        num_computed_tokens=290_000,
        output_token_ids=[5],
    )
    assert state.num_prompt_tokens == len(ids)
    tok = state.get_token_id(123)
    assert type(tok) is int and tok == ids[123]
    assert state.get_token_id(len(ids)) == 5


def test_on_keeps_lists_when_short_or_changed(monkeypatch, restore_classes):
    turn_on(monkeypatch, compact_new_req_tokens=True, compact_new_req_tokens_min=4096)
    cpt.install_compact_prompt_tokens()
    assert cpt.to_compact(list(range(100)), 4096) is None
    assert cpt.to_compact([2**40] * 5000, 4096) is None  # does not fit int32
    short = list(range(100))
    assert (
        NewRequestData.from_request(_request(short), ([1],), []).prompt_token_ids
        is short
    )
    # The prompt changed after the conversion (e.g. a P/D pop): send the list.
    ids = list(range(5000))
    req = _request(ids)
    cpt._ARRAYS[req] = cpt.to_compact(ids, 4096)
    ids.pop()
    assert NewRequestData.from_request(req, ([1],), []).prompt_token_ids is ids


def test_preprocess_add_request_attaches_array(monkeypatch, restore_classes):
    """The real upstream preprocess_add_request and Request: the wrapper keeps
    its result, attaches the array, and NewRequestData sends it."""
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request

    turn_on(monkeypatch, compact_new_req_tokens=True, compact_new_req_tokens_min=4096)
    cpt.install_compact_prompt_tokens()
    ids = list(range(8192))
    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, 2)
    request = EngineCoreRequest(
        request_id="r0",
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        current_wave=3,
    )
    # What preprocess_add_request reads of the engine core, with nothing set.
    core = SimpleNamespace(
        mm_receiver_cache=None,
        vllm_config=SimpleNamespace(watermark_config=None),
        prefix_hash_config=None,
        request_block_hasher=None,
        structured_output_manager=None,
    )
    req, wave = EngineCore.preprocess_add_request(core, request)
    assert type(req) is Request and wave == 3
    arr = cpt._ARRAYS[req]
    assert arr.dtype == np.int32 and arr.tolist() == ids
    assert list(req.prompt_token_ids) == ids  # the engine core keeps its own
    sent = NewRequestData.from_request(req, ([1],), []).prompt_token_ids
    assert sent is arr


def _engine_core_request(ids):
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, 2)
    return EngineCoreRequest(
        request_id="r0",
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        current_wave=0,
    )


# What preprocess_add_request reads of the engine core, with nothing set.
_CORE = SimpleNamespace(
    mm_receiver_cache=None,
    vllm_config=SimpleNamespace(watermark_config=None),
    prefix_hash_config=None,
    request_block_hasher=None,
    structured_output_manager=None,
)


def test_off_through_the_patch_registry_is_main_then_on_installs(
    monkeypatch, restore_classes
):
    """The real registry entry: with the feature off every stage leaves the
    three classes as on main and the real engine core -> worker path sends
    the request's own list; a later stage with the feature on installs it."""
    from vllm_torchtpu import patch_registry

    target = "vllm_torchtpu.core.compact_prompt_tokens:install_compact_prompt_tokens"
    (entry,) = [p for p in patch_registry.PATCHES if p.target == target]
    monkeypatch.setattr(patch_registry, "PATCHES", (entry,))
    monkeypatch.setattr(patch_registry, "_applied", set())
    before = [cls.__dict__[name] for cls, name in _PATCHED]

    for stage in entry.stages:
        patch_registry.apply(stage)
    assert [cls.__dict__[name] for cls, name in _PATCHED] == before
    assert target not in patch_registry._applied
    ids = list(range(8192))
    req, _ = EngineCore.preprocess_add_request(_CORE, _engine_core_request(ids))
    assert req not in cpt._ARRAYS
    sent = NewRequestData.from_request(req, ([1],), []).prompt_token_ids
    assert sent is req.prompt_token_ids and list(sent) == ids

    turn_on(monkeypatch, compact_new_req_tokens=True, compact_new_req_tokens_min=4096)
    patch_registry.apply(entry.stages[-1])
    assert target in patch_registry._applied
    req, _ = EngineCore.preprocess_add_request(_CORE, _engine_core_request(ids))
    sent = NewRequestData.from_request(req, ([1],), []).prompt_token_ids
    assert isinstance(sent, np.ndarray) and sent.tolist() == ids


def test_fields_stay_out_of_the_compile_cache_key(monkeypatch):
    """Host-only: turning the fields on changes no compiled program, so the
    TPU compile cache key does not see them."""
    turn_on(monkeypatch, compact_new_req_tokens=True, compact_new_req_tokens_min=8192)
    assert model_features.non_default() == {
        "compact_new_req_tokens": True,
        "compact_new_req_tokens_min": 8192,
    }
    assert model_features.compile_key_features() == {}


def test_once_logs_use_hashable_constant_args(monkeypatch):
    """warning_once avoids retaining Exception objects; info_once avoids
    per-request lengths so dedup fires once."""
    warnings = []
    infos = []
    monkeypatch.setattr(
        cpt.logger, "warning_once", lambda msg, *args: warnings.append((msg, args))
    )
    monkeypatch.setattr(
        cpt.logger, "info_once", lambda msg, *args: infos.append((msg, args))
    )
    assert cpt.to_compact([2**40] * 5000, 4096) is None
    assert len(warnings) == 1
    assert all(isinstance(arg, str) for arg in warnings[0][1])

    ids = list(range(5000))
    req = _request(ids)
    cpt._ARRAYS[req] = cpt.to_compact(ids, 4096)
    ids.pop()
    assert cpt.compact_for(req, ids) is None
    assert len(infos) == 1
    assert infos[0][1] == ()
