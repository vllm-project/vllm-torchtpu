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
"""CPU unit tests for native frontend prompt block hashing via PrefixHashConfig."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import msgspec.msgpack
import pytest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    frontend_block_hashes,
    get_request_block_hasher,
)
from vllm.v1.engine import (
    EngineCoreReadyResponse,
    EngineCoreRequest,
    PrefixHashConfig,
)
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    DPAsyncMPClient,
    MPClient,
    SyncMPClient,
)
from vllm.v1.request import Request

from vllm_torchtpu.additional_config_flags import FRONTEND_BLOCK_HASH_KEY
from vllm_torchtpu.core import frontend_block_hash


def _sample_request(with_mm: bool = False) -> EngineCoreRequest:
    prompt_ids = [i % 997 for i in range(64 * 5 + 19)]
    mm = (
        [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="img-1",
                mm_position=PlaceholderRange(offset=32, length=128),
            ),
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="img-2",
                mm_position=PlaceholderRange(offset=200, length=96),
            ),
        ]
        if with_mm
        else None
    )
    return EngineCoreRequest(
        request_id="req-1",
        prompt_token_ids=prompt_ids,
        mm_features=mm,
        sampling_params=SamplingParams(),
        pooling_params=None,
        eos_token_id=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt="salt-1",
        data_parallel_rank=None,
    )


class TestFrontendBlockHash:
    @pytest.mark.parametrize("with_mm", [False, True])
    def test_frontend_hashes_use_cfg_none_hash_and_match_engine(
        self, with_mm: bool, monkeypatch: pytest.MonkeyPatch
    ):
        saved_none_hash = kv_cache_utils.NONE_HASH
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", saved_none_hash)

        # Simulate a different process-local NONE_HASH than EngineCore's cfg.
        kv_cache_utils.NONE_HASH = b"frontend-stale-root-000000000000"
        engine_root = b"engine-core-root-hash-1234567890"
        cfg = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=64,
            none_hash=engine_root,
            num_lookahead_tokens=0,
        )
        hasher = frontend_block_hash.build_prompt_block_hasher(cfg)
        assert kv_cache_utils.NONE_HASH == engine_root

        client = SimpleNamespace(_tpu_prompt_block_hasher=hasher)
        req = _sample_request(with_mm=with_mm)
        attached = frontend_block_hash.maybe_attach_block_hashes(client, req)
        assert attached.block_hashes is not None
        assert len(attached.block_hashes) == 5

        validated = frontend_block_hashes(attached, cfg)
        hash_fn = get_hash_fn_by_name("sha256")
        engine_hasher = get_request_block_hasher(64, hash_fn, 0)
        ref = Request.from_engine_core_request(req, engine_hasher, None)
        assert validated == ref.block_hashes

        from_frontend = Request.from_engine_core_request(
            attached, engine_hasher, validated
        )
        assert from_frontend.block_hashes == ref.block_hashes

    @pytest.mark.parametrize("flag_on", [False, True])
    def test_patch_frontend_block_hash_and_mp_client_wrappers(
        self, flag_on: bool, monkeypatch: pytest.MonkeyPatch
    ):
        saved_none_hash = kv_cache_utils.NONE_HASH
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", saved_none_hash)

        sync_seen: list[EngineCoreRequest] = []
        async_seen: list[EngineCoreRequest] = []
        dp_seen: list[EngineCoreRequest] = []

        monkeypatch.setattr(MPClient, "_apply_ready_response", lambda self, p: None)
        monkeypatch.setattr(
            SyncMPClient, "add_request", lambda self, r: sync_seen.append(r)
        )

        async def _rec_async(self, r):
            async_seen.append(r)

        async def _rec_dp(self, r):
            dp_seen.append(r)

        monkeypatch.setattr(AsyncMPClient, "add_request_async", _rec_async)
        monkeypatch.setattr(DPAsyncMPClient, "add_request_async", _rec_dp)

        # Disabled / None vllm_config returns False and leaves MPClient unpatched.
        assert frontend_block_hash.patch_frontend_block_hash(None) is False
        assert not getattr(
            MPClient._apply_ready_response, frontend_block_hash._PATCH_FLAG, False
        )

        # Opted-in config installs wrappers once (idempotent on second call).
        cfg_on = SimpleNamespace(additional_config={FRONTEND_BLOCK_HASH_KEY: True})
        assert frontend_block_hash.patch_frontend_block_hash(cfg_on) is None
        wrapped_apply = MPClient._apply_ready_response
        assert getattr(wrapped_apply, frontend_block_hash._PATCH_FLAG, False)
        assert frontend_block_hash.patch_frontend_block_hash(cfg_on) is None
        assert MPClient._apply_ready_response is wrapped_apply

        prefix_cfg = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=64,
            none_hash=b"engine-core-root-hash-abcdefghij",
            num_lookahead_tokens=0,
        )
        payload = msgspec.msgpack.encode(
            EngineCoreReadyResponse(
                num_gpu_blocks=16,
                block_size=64,
                max_model_len=1024,
                prefix_hash_config=prefix_cfg,
            )
        )
        client = object.__new__(SyncMPClient)
        client.vllm_config = SimpleNamespace(
            additional_config={FRONTEND_BLOCK_HASH_KEY: flag_on}
        )
        MPClient._apply_ready_response(client, payload)
        assert ("_tpu_prompt_block_hasher" in client.__dict__) is flag_on

        req = _sample_request()
        SyncMPClient.add_request(client, req)
        asyncio.run(AsyncMPClient.add_request_async(client, req))
        asyncio.run(DPAsyncMPClient.add_request_async(client, req))
        for seen in (sync_seen, async_seen, dp_seen):
            assert len(seen) == 1
            if flag_on:
                assert seen[0].block_hashes is not None
                assert len(seen[0].block_hashes) == 5
            else:
                assert seen[0].block_hashes is None

    @pytest.mark.parametrize(
        ("prompt_token_ids", "block_hashes"),
        [
            ([1, 2, 3], [b"existing"]),
            (None, None),
        ],
    )
    def test_noop_when_already_hashed_or_no_prompt_tokens(
        self, prompt_token_ids, block_hashes
    ):
        req = EngineCoreRequest(
            request_id="req-skip",
            prompt_token_ids=prompt_token_ids,
            mm_features=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            eos_token_id=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            block_hashes=block_hashes,
        )
        client = SimpleNamespace(_tpu_prompt_block_hasher=lambda _r: [b"new"])
        assert frontend_block_hash.maybe_attach_block_hashes(client, req) is req
