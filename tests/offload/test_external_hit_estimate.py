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
"""The offloading scheduler's host-tier hit estimate.

``TpuPipelineChunkScheduler._external_warmth`` ranks waiting requests by
it, so a request whose prefix is in the host tier is not sorted as a cold
prompt. These tests run the real lookup (upstream
OffloadingConnectorScheduler) and the real RaidenOffloadingManager over the
fake store, on a full-attention group and a Mamba group, as in
TestDivergedHybridHitLookup.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import PropertyMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_raiden_store_offload as tro  # noqa: E402

CONN = "vllm_torchtpu.offload.raiden_connector"


class TestExternalHitEstimate(unittest.TestCase):
    # The lookup tests' harness, reached through the module so that pytest
    # does not collect those tests a second time here.
    _Lookup = tro.TestDivergedHybridHitLookup
    BLOCK = _Lookup.BLOCK
    PROMPT = _Lookup.PROMPT
    LOCAL = _Lookup.LOCAL
    ATTN = _Lookup.ATTN
    MAMBA = _Lookup.MAMBA

    setUp = _Lookup.setUp
    _key = _Lookup._key
    _seed = _Lookup._seed
    _hit = _Lookup._hit

    def _estimate(self, local: int | None = None) -> int:
        return self.scheduler.estimate_external_hit_tokens(
            self.request, self.LOCAL if local is None else local
        )

    def _host_warm(self) -> None:
        # Attention chunks 1-3 and the Mamba state at the end of chunk 3.
        self._seed(self.ATTN, 1, 2, 3)
        self._seed(self.MAMBA, 3)

    def test_estimate_is_the_hit_the_lookup_then_loads(self):
        self._host_warm()
        self.assertEqual(self._estimate(), 3 * self.BLOCK)
        self.assertEqual(self._hit(), 3 * self.BLOCK)

    def test_estimate_ends_at_the_newest_recurrent_state(self):
        self._seed(self.ATTN, 1, 2, 3)
        self._seed(self.MAMBA, 2)
        self.assertEqual(self._estimate(), 2 * self.BLOCK)

    def test_no_estimate_without_the_recurrent_state(self):
        self._seed(self.ATTN, 1, 2, 3)
        self.assertEqual(self._estimate(), 0)

    def test_estimate_counts_from_an_unaligned_local_hit(self):
        # The lookup starts at the chunk-aligned local hit; the answer is what
        # lies past the caller's own local hit.
        self._host_warm()
        self.assertEqual(self._estimate(self.LOCAL + 4), 3 * self.BLOCK - 4)

    def test_estimate_changes_nothing(self):
        self._host_warm()
        req_status = self.scheduler._req_status["req"]
        req_status.num_locally_computed_tokens = 7
        req_status.partial_tail_boundary = 5
        num_calls = len(self.store.calls)

        self.assertEqual(self._estimate(), 3 * self.BLOCK)

        calls = self.store.calls[num_calls:]
        self.assertTrue(calls)
        # Only unpinned probes: no pin, no release (a touch), no insert.
        self.assertEqual({c.name for c in calls}, {"lookup"})
        self.assertTrue(all(c.args[2] is False for c in calls))
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(req_status.num_locally_computed_tokens, 7)
        self.assertEqual(req_status.partial_tail_boundary, 5)
        self.assertEqual(self.scheduler._jobs, {})
        self.assertIsNone(self.scheduler._step_region)

    def test_the_probe_floors_the_partial_tail_at_the_asked_local_hit(self):
        """The partial-tail lookup under host_tier_recency skips a boundary
        at or below the recorded local hit (_tpu_local_hit_tokens). A higher
        hit recorded on an earlier step would hide a host-tier tail above the
        local hit the estimate is asked from, so the probe reads that local
        hit instead, and restores the recorded one, or its absence."""
        from vllm_torchtpu.offload import raiden_connector

        self._host_warm()
        floors = []
        lookup = self.scheduler._lookup

        def recording(req_status, *args, **kwargs):
            floors.append(raiden_connector._local_hit_tokens(req_status.req))
            return lookup(req_status, *args, **kwargs)

        with patch.object(self.scheduler, "_lookup", side_effect=recording):
            # Recorded on an earlier step, before HBM evicted its tail.
            self.request._tpu_local_hit_tokens = 4 * self.BLOCK
            self.assertEqual(self._estimate(), 3 * self.BLOCK)
            self.assertEqual(self.request._tpu_local_hit_tokens, 4 * self.BLOCK)
            del self.request._tpu_local_hit_tokens
            # A fresh answer (no reuse of the cached one).
            self.scheduler._external_hit_estimates.clear()
            self.assertEqual(self._estimate(self.LOCAL + 4), 3 * self.BLOCK - 4)
            self.assertFalse(hasattr(self.request, "_tpu_local_hit_tokens"))
        self.assertEqual(floors, [self.LOCAL, self.LOCAL + 4])

    def test_the_estimate_holds_the_manager_outside_the_step_region(self):
        """The pipeline chunk scheduler asks for the estimate before vLLM's
        schedule() opens the step region: the probe then takes the manager
        lock itself, once. Inside the region, which already holds the
        manager, the probe does not take the lock again."""
        self._host_warm()
        lock = tro._RecordingLock()
        held: list[bool] = []
        quiet_lookup = self.scheduler._quiet_lookup

        def probe(*args, **kwargs):
            held.append(lock.held)
            return quiet_lookup(*args, **kwargs)

        self.scheduler._quiet_lookup = probe
        self.assertIsNone(self.scheduler._step_region)
        # The manager's lock is a read-only property: swap it on the class.
        with patch.object(
            type(self.scheduler.manager), "lock", PropertyMock(return_value=lock)
        ):
            self.assertEqual(self._estimate(), 3 * self.BLOCK)
            self.assertEqual((lock.entries, lock.held, held), (1, False, [True]))
            # A fresh answer inside the region (no reuse of the cached one).
            self.scheduler._external_hit_estimates.clear()
            self.scheduler._step_region = object()
            try:
                self.assertEqual(self._estimate(), 3 * self.BLOCK)
            finally:
                self.scheduler._step_region = None
        self.assertEqual((lock.entries, held), (1, [True, False]))

    def test_estimate_is_reused_for_its_ttl(self):
        from vllm_torchtpu.offload.raiden_connector import (
            _EXTERNAL_HIT_ESTIMATE_TTL_S as TTL,
        )

        self._host_warm()
        with patch(f"{CONN}.time.monotonic", return_value=100.0):
            self.assertEqual(self._estimate(), 3 * self.BLOCK)
        tro.displace_entries(self.store, self._key(self.MAMBA, 3))
        with patch(f"{CONN}.time.monotonic", return_value=100.0 + TTL / 2):
            self.assertEqual(self._estimate(), 3 * self.BLOCK)
        with patch(f"{CONN}.time.monotonic", return_value=100.0 + TTL):
            self.assertEqual(self._estimate(), 0)

    def test_estimate_is_asked_again_for_another_local_hit(self):
        self._host_warm()
        with patch(f"{CONN}.time.monotonic", return_value=100.0):
            self.assertEqual(self._estimate(), 3 * self.BLOCK)
            tro.displace_entries(self.store, self._key(self.MAMBA, 3))
            self.assertEqual(self._estimate(2 * self.BLOCK), 0)

    def test_estimate_is_asked_again_when_the_request_gains_a_hash_block(self):
        """An answer is reused only while the request's block hashes are
        unchanged: a request whose output fills another block within the TTL
        (as a preempted request's can) is probed again, and the new block's
        chunk counts."""
        # Attention chunks 1-4 and the Mamba state at the end of chunk 4.
        self._seed(self.ATTN, 1, 2, 3, 4)
        self._seed(self.MAMBA, 4)
        with patch(f"{CONN}.time.monotonic", return_value=100.0):
            self.assertEqual(self._estimate(), 4 * self.BLOCK)
            # A block of output: a sixth block hash, and 97 tokens, so a hit
            # can reach the end of chunk 5.
            self.request.append_output_token_ids(list(range(self.BLOCK)))
            self.assertEqual(len(self.request.block_hashes), 6)
            self._seed(self.ATTN, 5)
            self._seed(self.MAMBA, 5)
            self.assertEqual(self._estimate(), 5 * self.BLOCK)

    def test_a_negative_local_hit_counts_as_zero(self):
        """The probe's floor is the local hit clamped at 0, and so is the
        answer's start, fresh or reused: the tokens past 0, not past the
        negative count."""
        self._seed(self.ATTN, 0, 1, 2, 3)
        self._seed(self.MAMBA, 3)
        with patch(f"{CONN}.time.monotonic", return_value=100.0):
            self.assertEqual(self._estimate(0), 4 * self.BLOCK)
            # Reused: the cached answer's local hit is the clamped 0.
            self.assertEqual(self._estimate(-3), 4 * self.BLOCK)
            self.scheduler._external_hit_estimates.clear()
            # Fresh.
            self.assertEqual(self._estimate(-3), 4 * self.BLOCK)

    def test_no_estimate_for_a_request_the_connector_does_not_track(self):
        self._host_warm()
        del self.scheduler._req_status["req"]
        num_calls = len(self.store.calls)
        self.assertEqual(self._estimate(), 0)
        self.assertEqual(self.store.calls[num_calls:], [])

    def test_no_estimate_while_a_transfer_is_in_flight(self):
        self._host_warm()
        self.scheduler._req_status["req"].transfer_jobs.add(1)
        self.assertEqual(self._estimate(), 0)

    def test_no_estimate_when_the_request_skips_the_prefix_cache(self):
        self._host_warm()
        self.request.skip_reading_prefix_cache = True
        self.assertEqual(self._estimate(), 0)

    def test_no_estimate_within_a_hash_block_of_the_end(self):
        self._host_warm()
        self.assertEqual(self._estimate(self.PROMPT - 1), 0)

    def test_estimate_inside_the_step_region_keeps_it_open(self):
        self._host_warm()
        self._hit()  # get_num_new_matched_tokens opens schedule()'s region.
        region = self.scheduler._step_region
        self.assertIsNotNone(region)
        with (
            patch(f"{CONN}.logger") as log,
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.logger"
            ) as upstream_log,
        ):
            self.assertEqual(self._estimate(), 3 * self.BLOCK)
        self.assertIs(self.scheduler._step_region, region)
        log.error.assert_not_called()
        upstream_log.error.assert_not_called()

    def test_answers_of_finished_requests_are_dropped(self):
        self._host_warm()
        self.scheduler._external_hit_estimates = {
            f"gone-{i}": (0, 0, 0.0, 0) for i in range(100)
        }
        self.assertEqual(self._estimate(), 3 * self.BLOCK)
        self.assertEqual(set(self.scheduler._external_hit_estimates), {"req"})

    def test_a_queued_request_is_estimated_from_its_arrival(self):
        """vLLM's Scheduler.add_request hands every new request to the
        connector's on_new_request (the multi-connector passes it to each
        child), which tracks it. So a request still queued behind others has
        its estimate before get_num_new_matched_tokens first reaches it."""
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher
        from vllm.v1.request import Request

        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
        )

        self._host_warm()
        params = SamplingParams(max_tokens=1)
        params.update_from_generation_config({}, 2)
        follow_up = Request(
            "follow-up",
            list(range(self.PROMPT)),
            params,
            None,
            block_hasher=get_request_block_hasher(self.BLOCK, sha256),
        )
        estimate = self.scheduler.estimate_external_hit_tokens
        # Not tracked yet: no estimate.
        self.assertEqual(estimate(follow_up, self.LOCAL), 0)
        connector = object.__new__(TPURaidenOffloadingConnector)
        connector.connector_scheduler = self.scheduler
        connector.on_new_request(follow_up)
        self.assertEqual(estimate(follow_up, self.LOCAL), 3 * self.BLOCK)

    def test_connector_reports_its_scheduler_estimate(self):
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
        )

        self._host_warm()
        connector = object.__new__(TPURaidenOffloadingConnector)
        connector.connector_scheduler = self.scheduler
        self.assertEqual(
            connector.estimate_external_hit_tokens(self.request, self.LOCAL),
            3 * self.BLOCK,
        )
        connector.connector_scheduler = None
        self.assertEqual(
            connector.estimate_external_hit_tokens(self.request, self.LOCAL), 0
        )


class TestExternalHitEstimateWithPartialTails(unittest.TestCase):
    """The estimate on the real scheduler with partial tails: hashes of 4
    tokens and chunks of 16, so a local hit can end inside a chunk, as in
    TestMatchedTokensOnTheRealScheduler, whose harness this reuses."""

    _Real = tro.TestMatchedTokensOnTheRealScheduler
    BLOCK = _Real.BLOCK
    HASH = _Real.HASH
    PROMPT = _Real.PROMPT
    ATTN = _Real.ATTN
    MAMBA = _Real.MAMBA

    setUp = _Real.setUp
    _scheduler = _Real._scheduler
    _request = _Real._request
    _seed_keys = _Real._seed_keys
    _resolver = _Real._resolver

    def test_an_answer_is_reused_only_for_its_own_local_hit(self):
        """The host tier holds a partial tail at 24 tokens. Under
        host_tier_recency the probe's floor is the local hit it is asked
        from, so from a local hit of 28 it skips that tail (HBM holds those
        tokens) and answers 0. Asked from 20 within the TTL, in the same
        chunk, the answer is the 4 tokens of the tail past 20, not the reused
        0. Without the option the probe has no floor, and the answer is 4
        too."""
        for recency in (False, True):
            with self.subTest(host_tier_recency=recency):
                sched, request = self._resolver(host_tier_recency=recency)
                self._seed_keys(request, (self.ATTN, self.MAMBA), 24)
                estimate = sched.estimate_external_hit_tokens
                with patch(f"{CONN}.time.monotonic", return_value=100.0):
                    self.assertEqual(estimate(request, 28), 0)
                    self.assertEqual(estimate(request, 20), 4)


if __name__ == "__main__":
    unittest.main()
