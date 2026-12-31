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

from types import SimpleNamespace

import msgspec.msgpack
import pytest
import torch
from vllm.lora.request import LoRARequest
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
    EngineCoreRequestType,
    PrefixHashConfig,
)
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    MPClient,
    SyncMPClient,
)
from vllm.v1.request import Request

from vllm_torchtpu.additional_config_flags import FRONTEND_BLOCK_HASH_KEY
from vllm_torchtpu.core import frontend_block_hash


def _sample_request(
    *,
    with_mm: bool = False,
    with_mixed_embeds: bool = False,
    with_lora: bool = False,
) -> EngineCoreRequest:
    prompt_len = 64 * 5 + 19
    prompt_ids = [i % 997 for i in range(prompt_len)]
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
    prompt_embeds = None
    prompt_is_token_ids = None
    if with_mixed_embeds:
        prompt_embeds = torch.arange(prompt_len * 4, dtype=torch.float32).reshape(
            prompt_len, 4
        )
        # Mark every 5th position as backed by prompt_embeds with non-zero sentinel ids.
        prompt_is_token_ids = [(i % 5) != 0 for i in range(prompt_len)]
        for i, is_tok in enumerate(prompt_is_token_ids):
            if not is_tok:
                prompt_ids[i] = 999999
    return EngineCoreRequest(
        request_id="req-1",
        prompt_token_ids=prompt_ids,
        mm_features=mm,
        sampling_params=SamplingParams(),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=(
            LoRARequest("adapter-a", 1, "/tmp/lora-a") if with_lora else None
        ),
        cache_salt="salt-1",
        data_parallel_rank=None,
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=prompt_is_token_ids,
    )


def _ready_payload(
    *,
    prefix_hash_config: PrefixHashConfig | None,
    dp_rank: int = 0,
    dp_size: int = 1,
) -> bytes:
    return msgspec.msgpack.encode(
        EngineCoreReadyResponse(
            max_model_len=1024,
            num_gpu_blocks=16,
            block_size=64,
            dp_stats_address=None,
            dtype="bfloat16",
            vllm_version="0.34.0",
            world_size=1,
            data_parallel_size=dp_size,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=dp_rank,
            max_num_seqs=16,
            max_num_batched_tokens=1024,
            instance_id=f"inst-{dp_rank}",
            supports_lora=False,
            max_loras=0,
            prefix_hash_config=prefix_hash_config,
        )
    )


class TestFrontendBlockHash:
    @pytest.mark.parametrize("with_mm", [False, True])
    @pytest.mark.parametrize("with_mixed_embeds", [False, True])
    @pytest.mark.parametrize("with_lora", [False, True])
    @pytest.mark.parametrize("num_lookahead_tokens", [0, 1, 2])
    def test_frontend_hashes_use_cfg_none_hash_and_match_engine(
        self,
        with_mm: bool,
        with_mixed_embeds: bool,
        with_lora: bool,
        num_lookahead_tokens: int,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Simulate a different process-local NONE_HASH than EngineCore's cfg,
        # and verify build_prompt_block_hasher does not mutate the global.
        stale_root = b"frontend-stale-root-000000000000"
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", stale_root, raising=False)

        engine_root = b"engine-core-root-hash-1234567890"
        cfg = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=64,
            none_hash=engine_root,
            num_lookahead_tokens=num_lookahead_tokens,
        )
        hasher = frontend_block_hash.build_prompt_block_hasher(cfg)
        assert stale_root == kv_cache_utils.NONE_HASH

        engine_id = (0).to_bytes(2, "little")
        client = SimpleNamespace(_tpu_prompt_block_hashers={engine_id: hasher})
        req = _sample_request(
            with_mm=with_mm,
            with_mixed_embeds=with_mixed_embeds,
            with_lora=with_lora,
        )
        attached = frontend_block_hash.maybe_attach_block_hashes(
            client, req, engine=engine_id
        )
        assert attached.block_hashes is not None
        assert len(attached.block_hashes) == 5
        assert stale_root == kv_cache_utils.NONE_HASH

        validated = frontend_block_hashes(attached, cfg)
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", engine_root, raising=False)
        hash_fn = get_hash_fn_by_name("sha256")
        engine_hasher = get_request_block_hasher(64, hash_fn, num_lookahead_tokens)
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
        stale_root = b"frontend-unchanged-root-00000000"
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", stale_root, raising=False)

        sync_seen: list[tuple[EngineCoreRequestType, object]] = []
        async_seen: list[tuple[EngineCoreRequestType, object, bytes | None]] = []

        monkeypatch.setattr(MPClient, "_apply_ready_response", lambda self, p: None)
        monkeypatch.setattr(
            SyncMPClient,
            "_send_input",
            lambda self, rt, r: sync_seen.append((rt, r)),
        )
        monkeypatch.setattr(
            AsyncMPClient,
            "_send_input",
            lambda self, rt, r, engine=None: async_seen.append((rt, r, engine)),
        )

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

        root0 = b"engine-core-root-hash-rank-00000"
        root1 = b"engine-core-root-hash-rank-11111"
        cfg0 = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=64,
            none_hash=root0,
            num_lookahead_tokens=0,
        )
        cfg1 = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=64,
            none_hash=root1,
            num_lookahead_tokens=0,
        )
        eng0 = (0).to_bytes(2, "little")
        eng1 = (1).to_bytes(2, "little")

        client = object.__new__(SyncMPClient)
        client.vllm_config = SimpleNamespace(
            additional_config={FRONTEND_BLOCK_HASH_KEY: flag_on}
        )
        client.core_engine = eng0
        MPClient._apply_ready_response(
            client, _ready_payload(prefix_hash_config=cfg0, dp_rank=0, dp_size=2)
        )
        MPClient._apply_ready_response(
            client, _ready_payload(prefix_hash_config=cfg1, dp_rank=1, dp_size=2)
        )
        assert ("_tpu_prompt_block_hashers" in client.__dict__) is flag_on
        assert stale_root == kv_cache_utils.NONE_HASH

        req = _sample_request()
        SyncMPClient._send_input(client, EngineCoreRequestType.ADD, req)
        AsyncMPClient._send_input(client, EngineCoreRequestType.ADD, req, eng0)
        AsyncMPClient._send_input(client, EngineCoreRequestType.ADD, req, eng1)
        AsyncMPClient._send_input(client, EngineCoreRequestType.ABORT, ["req-1"], eng0)

        assert len(sync_seen) == 1
        assert len(async_seen) == 3
        assert async_seen[2] == (EngineCoreRequestType.ABORT, ["req-1"], eng0)

        sync_req = sync_seen[0][1]
        async_req0 = async_seen[0][1]
        async_req1 = async_seen[1][1]
        assert isinstance(sync_req, EngineCoreRequest)
        assert isinstance(async_req0, EngineCoreRequest)
        assert isinstance(async_req1, EngineCoreRequest)
        if flag_on:
            assert sync_req.block_hashes is not None
            assert len(sync_req.block_hashes) == 5
            assert async_req0.block_hashes == sync_req.block_hashes
            assert async_req1.block_hashes is not None
            assert len(async_req1.block_hashes) == 5
            # Rank 0 and rank 1 have distinct none_hash roots; neither clobbers.
            assert async_req0.block_hashes != async_req1.block_hashes
        else:
            assert sync_req.block_hashes is None
            assert async_req0.block_hashes is None
            assert async_req1.block_hashes is None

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
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            block_hashes=block_hashes,
        )
        engine_id = (0).to_bytes(2, "little")
        client = SimpleNamespace(
            _tpu_prompt_block_hashers={engine_id: lambda _r: [b"new"]}
        )
        assert (
            frontend_block_hash.maybe_attach_block_hashes(client, req, engine=engine_id)
            is req
        )

    @pytest.mark.parametrize(
        "engine",
        [
            (99).to_bytes(2, "little"),
            None,
        ],
    )
    def test_warns_and_falls_back_on_missing_or_ambiguous_engine(
        self, engine: bytes | None, monkeypatch: pytest.MonkeyPatch
    ):
        warnings: list[tuple[object, ...]] = []

        def _warning_once(*args: object) -> None:
            # Mirror vLLM's lru_cache-backed warning_once requiring hashable args.
            hash(args)
            warnings.append(args)

        monkeypatch.setattr(
            frontend_block_hash,
            "logger",
            SimpleNamespace(warning_once=_warning_once),
        )
        eng0 = (0).to_bytes(2, "little")
        eng1 = (1).to_bytes(2, "little")
        client = SimpleNamespace(
            _tpu_prompt_block_hashers={
                eng0: lambda _r: [b"h0"],
                eng1: lambda _r: [b"h1"],
            }
        )
        req = _sample_request()
        assert (
            frontend_block_hash.maybe_attach_block_hashes(client, req, engine=engine)
            is req
        )
        assert len(warnings) == 1
        assert FRONTEND_BLOCK_HASH_KEY in warnings[0]
        assert engine in warnings[0]
        assert (eng0, eng1) in warnings[0]
