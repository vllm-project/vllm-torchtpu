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
"""PrefixAwareScheduler leaves out of `CachedRequestData.all_token_ids` the
token ids no worker reads, on a real async vLLM scheduler over a CPU KV cache
(PrefillSpacingScheduler, a PrefixAwareScheduler)."""

import pytest

from tests.core import test_prefill_spacing_srpt as srpt
from tests.core.test_prefill_spacing_cadence import _req, _step, _with_decoder

# Shared fixtures.
clock = srpt.clock
model_config = srpt.model_config


@pytest.fixture(autouse=True)
def _skip_unread(monkeypatch):
    monkeypatch.setenv("TPU_SKIP_UNREAD_CACHED_TOKEN_IDS", "1")


def test_paced_prefill_chunk_ships_no_token_ids(model_config, monkeypatch, clock):
    """Cadence 2: a long prompt runs one chunk, then two decode-only steps, so
    every later chunk follows a step that skipped the request."""
    s, h = _with_decoder(model_config, monkeypatch, clock, cadence=2)
    s.add_request(_req("long", 200, h, 2, clock.t))
    prev: set[str] = set()
    skipped_then_resumed = 0
    for _ in range(9):
        out = s.schedule()
        cached = out.scheduled_cached_reqs
        if "long" in cached.req_ids and "long" not in prev:
            skipped_then_resumed += 1
        assert "long" not in cached.all_token_ids
        prev = set(out.num_scheduled_tokens)
    assert skipped_then_resumed == 2
    assert "long" not in s.prev_step_scheduled_req_ids


def test_request_with_outputs_keeps_its_token_ids(model_config, monkeypatch, clock):
    """A request with output tokens that missed the previous step still ships
    its token ids: the worker re-adds it from them."""
    s, _ = _with_decoder(model_config, monkeypatch, clock)
    assert _step(s) == {"dec": 1}
    s.prev_step_scheduled_req_ids.clear()
    out = s.schedule()
    assert out.scheduled_cached_reqs.all_token_ids["dec"] == list(
        s.requests["dec"].all_token_ids
    )


def test_flag_off_keeps_vllm_builder(model_config, monkeypatch, clock):
    """Without TPU_SKIP_UNREAD_CACHED_TOKEN_IDS a paced prefill chunk after a
    skipped step ships its token ids, as vLLM builds them."""
    monkeypatch.setenv("TPU_SKIP_UNREAD_CACHED_TOKEN_IDS", "0")
    s, h = _with_decoder(model_config, monkeypatch, clock, cadence=2)
    s.add_request(_req("long", 200, h, 2, clock.t))
    prev: set[str] = set()
    shipped = 0
    for _ in range(9):
        out = s.schedule()
        cached = out.scheduled_cached_reqs
        if "long" in cached.req_ids and "long" not in prev:
            assert "long" in cached.all_token_ids
            shipped += 1
        prev = set(out.num_scheduled_tokens)
    assert shipped == 2
