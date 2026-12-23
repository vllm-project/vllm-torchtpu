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

import pytest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    frontend_block_hashes,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.request import Request

from vllm_torchtpu.core import frontend_block_hash


class TestFrontendBlockHash:
    @pytest.mark.parametrize("with_mm", [False, True])
    def test_frontend_hashes_match_engine_core_request_hasher(
        self, with_mm: bool, monkeypatch: pytest.MonkeyPatch
    ):
        saved_none_hash = kv_cache_utils.NONE_HASH
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", saved_none_hash)

        hash_fn = get_hash_fn_by_name("sha256")
        init_none_hash(hash_fn)
        cfg = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=64,
            none_hash=kv_cache_utils.NONE_HASH,
            num_lookahead_tokens=0,
        )
        client = SimpleNamespace(
            _tpu_prompt_block_hasher=frontend_block_hash.build_prompt_block_hasher(cfg)
        )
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
        req = EngineCoreRequest(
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

        attached = frontend_block_hash.maybe_attach_block_hashes(client, req)
        assert attached.block_hashes is not None
        assert len(attached.block_hashes) == 5

        validated = frontend_block_hashes(attached, cfg)
        engine_hasher = get_request_block_hasher(64, hash_fn, 0)
        ref = Request.from_engine_core_request(req, engine_hasher, None)
        assert validated == ref.block_hashes

        # Passing validated frontend hashes into Request skips re-hashing and
        # yields identical Request.block_hashes.
        from_frontend = Request.from_engine_core_request(
            attached, engine_hasher, validated
        )
        assert from_frontend.block_hashes == ref.block_hashes

    def test_noop_when_disabled_or_already_hashed(self):
        req = EngineCoreRequest(
            request_id="req-2",
            prompt_token_ids=[1, 2, 3],
            mm_features=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            eos_token_id=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            block_hashes=[b"existing"],
        )
        client_off = SimpleNamespace()
        assert frontend_block_hash.maybe_attach_block_hashes(client_off, req) is req
        client_on = SimpleNamespace(_tpu_prompt_block_hasher=lambda _r: [b"new"])
        assert frontend_block_hash.maybe_attach_block_hashes(client_on, req) is req
