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
"""Unit tests for TPUMultiConnector.

TPUMultiConnector adds TPU-specific method fan-out on top of upstream
MultiConnector. Children come entirely from the explicit
``kv_connector_extra_config["connectors"]`` list. The tests here run the
real upstream __init__, with fake child connector classes resolved from this
module via kv_connector_module_path (the same mechanism the recipe uses for
the real children). No TPU or network access is required.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu.distributed.kv_transfer import tpu_multi_connector
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
    TPUMultiKVConnectorMetadata,
)


class _FakeRaidenChild:
    """Stands in for TPURaidenConnector: accepts a runner."""

    def __init__(self, vllm_config, role, kv_cache_config):
        self.vllm_config = vllm_config
        self.role = role
        self.kv_cache_config = kv_cache_config
        self.runner = None

    def register_runner(self, runner):
        self.runner = runner

    def get_block_ids_with_load_errors_group_index(self):
        return 2


class _FakeOffloadChild:
    """Stands in for OffloadingConnector: no register_runner, like
    upstream connectors."""

    def __init__(self, vllm_config, role, kv_cache_config):
        self.vllm_config = vllm_config
        self.role = role
        self.kv_cache_config = kv_cache_config
        self.attached_pool = None

    def attach_block_pool(self, block_pool):
        self.attached_pool = block_pool

    def peek_external_prefix_tokens(self, request, num_local_tokens):
        return 1024


class _CapableChild(_FakeOffloadChild):
    """Completes divergent local hybrid hits, like a prefix-aware consumer."""

    supports_divergent_local_hybrid_hits = True


class _IncapableChild(_FakeOffloadChild):
    supports_divergent_local_hybrid_hits = False


def _make_vllm_config(
    kv_role="kv_consumer", children=("_FakeRaidenChild", "_FakeOffloadChild")
):
    # Mirrors the disagg-offloading recipe shape (raiden child inheriting the
    # outer role + offloading child as kv_both), with the child classes
    # pointed at this module instead of the real connectors.
    first, second = children
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPUMultiConnector",
            kv_connector_module_path=(
                "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector"
            ),
            kv_role=kv_role,
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": first,
                        "kv_connector_module_path": __name__,
                        "kv_role": kv_role,
                    },
                    {
                        "kv_connector": second,
                        "kv_connector_module_path": __name__,
                        "kv_role": "kv_both",
                    },
                ],
            },
        ),
        # The fake children don't implement SupportsHMA, so hybrid KV cache
        # management must be off for upstream __init__'s HMA assert.
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
    )


def _build(role=KVConnectorRole.WORKER):
    return TPUMultiConnector(_make_vllm_config(), role, MagicMock())


class TestTPUMultiConnectorConstruction:
    def test_children_built_from_explicit_connectors_config(self):
        connector = _build()

        raiden, offload = connector._connectors
        assert isinstance(raiden, _FakeRaidenChild)
        assert isinstance(offload, _FakeOffloadChild)

    def test_each_child_gets_its_own_kv_transfer_config(self):
        connector = _build()

        raiden, offload = connector._connectors
        assert raiden.vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        assert offload.vllm_config.kv_transfer_config.kv_role == "kv_both"

    def test_role_and_kv_cache_config_forwarded_to_children(self):
        kv_cache_config = MagicMock()
        connector = TPUMultiConnector(
            _make_vllm_config(), KVConnectorRole.WORKER, kv_cache_config
        )

        for child in connector._connectors:
            assert child.role == KVConnectorRole.WORKER
            assert child.kv_cache_config is kv_cache_config


class TestTPUMultiConnectorRegisterRunner:
    def test_runner_reaches_children_that_accept_it(self):
        # tpu_runner dispatches register_runner via hasattr; upstream
        # MultiConnector doesn't forward it, so without this fan-out the
        # Raiden child fails with "register_runner must be called before
        # transfer" on the first load. The offload child has no
        # register_runner and must be skipped without raising.
        connector = _build()
        runner = MagicMock()

        connector.register_runner(runner)

        raiden, _ = connector._connectors
        assert raiden.runner is runner

    def test_upstream_still_lacks_register_runner(self):
        # The override exists only because upstream MultiConnector doesn't
        # forward register_runner; if this starts failing, upstream grew
        # native support and the override should be dropped.
        assert not hasattr(MultiConnector, "register_runner")


def test_failed_load_group_index_reaches_child_connector():
    assert _build().get_block_ids_with_load_errors_group_index() == 2


def test_attach_block_pool_and_peek_external_prefix_reach_offload_child():
    connector = _build(role=KVConnectorRole.SCHEDULER)
    pool = object()

    connector.attach_block_pool(pool)

    _, offload = connector._connectors
    assert offload.attached_pool is pool
    assert connector.peek_external_prefix_tokens(object(), 0) == 1024


def test_conflicting_group_indices_across_children_raise():
    # A single scalar can't scope errors from two groups; mis-scoping would
    # make the scheduler recompute the wrong group's blocks, so it must fail
    # loudly instead.
    connector = _build()
    conflicting = MagicMock()
    conflicting.get_block_ids_with_load_errors_group_index.return_value = 3
    connector._connectors.append(conflicting)

    with pytest.raises(RuntimeError, match="Conflicting"):
        connector.get_block_ids_with_load_errors_group_index()


class TestTPUMultiConnectorDivergentHitWarning:
    @pytest.mark.parametrize(
        ("children", "warns"),
        [
            # One child turns suffix loads off for the whole engine.
            (("_CapableChild", "_IncapableChild"), True),
            # A child without the property reads as incapable, as upstream.
            (("_CapableChild", "_FakeOffloadChild"), True),
            (("_CapableChild", "_CapableChild"), False),
            # Nothing asked for suffix loads, so nothing was lost.
            (("_IncapableChild", "_FakeOffloadChild"), False),
        ],
    )
    def test_warns_when_a_child_disables_divergent_hits(
        self, children, warns, monkeypatch
    ):
        log = MagicMock()
        monkeypatch.setattr(tpu_multi_connector, "logger", log)

        TPUMultiConnector(
            _make_vllm_config(children=children),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )

        assert log.warning.called is warns

    def test_workers_do_not_warn(self, monkeypatch):
        # Only the scheduler consults the capability.
        log = MagicMock()
        monkeypatch.setattr(tpu_multi_connector, "logger", log)

        TPUMultiConnector(
            _make_vllm_config(children=("_CapableChild", "_IncapableChild")),
            KVConnectorRole.WORKER,
            MagicMock(),
        )

        assert not log.warning.called

    def test_producers_do_not_warn(self, monkeypatch):
        # Prefill wraps a producer transfer child, which always reports False,
        # with an offload child that reports True when the flag is on. Only a
        # consumer starts from a decode-local hit, so that mix loses nothing.
        log = MagicMock()
        monkeypatch.setattr(tpu_multi_connector, "logger", log)

        TPUMultiConnector(
            _make_vllm_config(
                kv_role="kv_producer", children=("_IncapableChild", "_CapableChild")
            ),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )

        assert not log.warning.called


class _FakeComposableOffloadChild(OffloadingConnector):
    """Minimal OffloadingConnector subclass for composed-load unit tests."""

    supports_divergent_local_hybrid_hits = True

    def __init__(self, vllm_config, role, kv_cache_config):
        self.vllm_config = vllm_config
        self._role = role
        self.kv_cache_config = kv_cache_config
        self.matched: tuple[int | None, bool] = (0, False)
        self.matched_calls: list[int] = []
        self.alloc_calls: list[int] = []
        self.hit_source = CacheHitSource.HOST
        self.next_results = KVConnectorTransferResults()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.matched_calls.append(num_computed_tokens)
        return self.matched

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.alloc_calls.append(num_external_tokens)

    def get_external_cache_hit_sources(self, request, num_external_tokens):
        return {self.hit_source: num_external_tokens} if num_external_tokens else {}

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def bind_connector_metadata(self, connector_metadata):
        pass

    def get_transfer_results(self, finished_req_ids):
        res = self.next_results
        self.next_results = KVConnectorTransferResults()
        return res

    def request_finished(self, request, block_ids):
        return False, None


class _FakeSuffixPDChild:
    """Minimal Stage-3 suffix-capable consumer child for composed-load tests."""

    supports_divergent_local_hybrid_hits = True
    supports_suffix_composition = True

    def __init__(self, vllm_config, role, kv_cache_config):
        self.vllm_config = vllm_config
        self._role = role
        self.kv_cache_config = kv_cache_config
        self.transfer_tokens = 4071
        self.pd_async = True
        self.matched_calls: list[int] = []
        self.alloc_calls: list[int] = []
        self.hit_source = CacheHitSource.EXTERNAL_UNSPECIFIED
        self.next_results = KVConnectorTransferResults()

    @property
    def suffix_alignment_tokens(self) -> int:
        pc = self.vllm_config.parallel_config
        return self.vllm_config.cache_config.block_size * max(
            pc.prefill_context_parallel_size, pc.decode_context_parallel_size
        )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.matched_calls.append(num_computed_tokens)
        count = max(self.transfer_tokens - num_computed_tokens, 0)
        return count, (self.pd_async if count > 0 else False)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.alloc_calls.append(num_external_tokens)

    def get_external_cache_hit_sources(self, request, num_external_tokens):
        return {self.hit_source: num_external_tokens} if num_external_tokens else {}

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def bind_connector_metadata(self, connector_metadata):
        pass

    def get_transfer_results(self, finished_req_ids):
        res = self.next_results
        self.next_results = KVConnectorTransferResults()
        return res

    def request_finished(self, request, block_ids):
        return False, None


def _make_composed_config(
    *,
    kv_role="kv_consumer",
    children=("_FakeSuffixPDChild", "_FakeComposableOffloadChild"),
    block_size=128,
    pcp_size=1,
    dcp_size=8,
):
    cfg = _make_vllm_config(kv_role=kv_role, children=children)
    cfg.cache_config = SimpleNamespace(block_size=block_size, prefix_match_unit=None)
    cfg.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
    )
    return cfg


class TestTPUMultiConnectorComposedLoads:
    @pytest.mark.parametrize(
        "children",
        [
            ("_FakeSuffixPDChild", "_FakeComposableOffloadChild"),
            ("_FakeComposableOffloadChild", "_FakeSuffixPDChild"),
        ],
    )
    def test_composes_offload_prefix_and_stage3_suffix_in_either_order(self, children):
        sched = TPUMultiConnector(
            _make_composed_config(children=children),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        assert sched._composed_pair is not None
        offload_idx, pd_idx = sched._composed_pair
        offload = sched._connectors[offload_idx]
        pd = sched._connectors[pd_idx]
        offload.matched = (2048, True)
        pd.transfer_tokens = 4071
        req = SimpleNamespace(request_id="req-1")

        toks, is_async = sched.get_num_new_matched_tokens(req, 1024)
        assert (toks, is_async) == (3047, True)
        assert offload.matched_calls == [1024]
        assert pd.matched_calls == [3072]

        sched.update_state_after_alloc(req, MagicMock(), 3047)
        assert offload.alloc_calls == [2048]
        assert pd.alloc_calls == [999]

        sources = sched.get_external_cache_hit_sources(req, 3047)
        assert sources == {
            CacheHitSource.HOST: 2048,
            CacheHitSource.EXTERNAL_UNSPECIFIED: 999,
        }

        meta = sched.build_connector_meta(MagicMock())
        assert isinstance(meta, TPUMultiKVConnectorMetadata)
        assert meta.extra_async_recvs == {"req-1": 1}
        # Subsequent build clears one-shot extra_async_recvs.
        meta2 = sched.build_connector_meta(MagicMock())
        assert not isinstance(meta2, TPUMultiKVConnectorMetadata)

    def test_full_offload_hit_releases_pd_without_barrier(self):
        sched = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        pd, offload = sched._connectors
        offload.matched = (2048, True)
        pd.transfer_tokens = 2048
        req = SimpleNamespace(request_id="req-full-hit")

        assert sched.get_num_new_matched_tokens(req, 0) == (2048, True)
        assert pd.matched_calls == [2048]

        sched.update_state_after_alloc(req, MagicMock(), 2048)
        assert offload.alloc_calls == [2048]
        assert pd.alloc_calls == [0]

        meta = sched.build_connector_meta(MagicMock())
        assert not isinstance(meta, TPUMultiKVConnectorMetadata)

    def test_zero_offload_hit_delegates_only_to_pd(self):
        sched = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        pd, offload = sched._connectors
        offload.matched = (0, False)
        pd.transfer_tokens = 3071
        req = SimpleNamespace(request_id="req-miss")

        assert sched.get_num_new_matched_tokens(req, 0) == (3071, True)
        sched.update_state_after_alloc(req, MagicMock(), 3071)
        assert offload.alloc_calls == [0]
        assert pd.alloc_calls == [3071]
        assert not isinstance(
            sched.build_connector_meta(MagicMock()), TPUMultiKVConnectorMetadata
        )

    def test_deferred_offload_lookup_defers_without_querying_pd(self):
        sched = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        pd, offload = sched._connectors
        offload.matched = (None, False)
        req = SimpleNamespace(request_id="req-defer")

        assert sched.get_num_new_matched_tokens(req, 0) == (None, False)
        assert pd.matched_calls == []

    @pytest.mark.parametrize(
        ("offload_matched", "pd_async"),
        [
            ((512, True), True),  # unaligned to logical_block_tokens=1024
            ((1024, False), True),  # sync offload cannot compose with async PD
            ((1024, True), False),  # sync PD cannot compose with async offload
        ],
    )
    def test_unaligned_or_sync_falls_back_to_single_pd_load(
        self, offload_matched, pd_async
    ):
        sched = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        pd, offload = sched._connectors
        offload.matched = offload_matched
        pd.pd_async = pd_async
        pd.transfer_tokens = 3071
        req = SimpleNamespace(request_id="req-fallback")

        toks, is_async = sched.get_num_new_matched_tokens(req, 0)
        assert (toks, is_async) == (3071, pd_async)
        assert pd.matched_calls[-1] == 0

        sched.update_state_after_alloc(req, MagicMock(), 3071)
        assert offload.alloc_calls == [0]
        assert pd.alloc_calls == [3071]

    def test_scheduler_zero_override_and_mismatch_guard(self):
        sched = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        pd, offload = sched._connectors
        offload.matched = (1024, True)
        pd.transfer_tokens = 2047
        req = SimpleNamespace(request_id="req-zero")

        assert sched.get_num_new_matched_tokens(req, 0) == (2047, True)
        sched.update_state_after_alloc(req, MagicMock(), 0)
        assert offload.alloc_calls == [0]
        assert pd.alloc_calls == [0]
        assert not isinstance(
            sched.build_connector_meta(MagicMock()), TPUMultiKVConnectorMetadata
        )

        req2 = SimpleNamespace(request_id="req-bad")
        assert sched.get_num_new_matched_tokens(req2, 0) == (2047, True)
        with pytest.raises(ValueError, match="composed load token mismatch"):
            sched.update_state_after_alloc(req2, MagicMock(), 1500)

    def test_producer_never_enables_composed_loads(self):
        sched = TPUMultiConnector(
            _make_composed_config(kv_role="kv_producer"),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        assert sched._composed_pair is None

    def test_worker_barrier_joins_across_steps_and_same_step(self):
        worker = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.WORKER,
            MagicMock(),
        )
        pd, offload = worker._connectors
        meta = TPUMultiKVConnectorMetadata(
            metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
            extra_async_recvs={"r1": 1, "r2": 1},
        )
        worker.bind_connector_metadata(meta)

        # Step 1: r1 finishes offload only (must stay held); r2 finishes both.
        offload.next_results = KVConnectorTransferResults(finished_recving={"r1", "r2"})
        pd.next_results = KVConnectorTransferResults(finished_recving={"r2"})
        res1 = worker.get_transfer_results(set())
        assert res1.finished_recving == {"r2"}
        assert res1.failed_recving == set()

        # Step 2: r1 finishes PD -> now released.
        pd.next_results = KVConnectorTransferResults(finished_recving={"r1"})
        res2 = worker.get_transfer_results(set())
        assert res2.finished_recving == {"r1"}
        assert res2.failed_recving == set()

    def test_worker_barrier_defers_early_child_failure(self):
        worker = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.WORKER,
            MagicMock(),
        )
        pd, offload = worker._connectors
        meta = TPUMultiKVConnectorMetadata(
            metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
            extra_async_recvs={"r-fail": 1},
        )
        worker.bind_connector_metadata(meta)

        # Step 1: PD fails early while offload is still transferring.
        pd.next_results = KVConnectorTransferResults(
            finished_recving={"r-fail"},
            failed_recving={"r-fail"},
        )
        res1 = worker.get_transfer_results(set())
        assert res1.finished_recving == set()
        assert res1.failed_recving == set()

        # Step 2: offload succeeds -> release r-fail as failed.
        offload.next_results = KVConnectorTransferResults(finished_recving={"r-fail"})
        res2 = worker.get_transfer_results(set())
        assert res2.finished_recving == {"r-fail"}
        assert res2.failed_recving == {"r-fail"}

    def test_request_finished_and_reprobe_clear_composed_state(self):
        sched = TPUMultiConnector(
            _make_composed_config(),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        pd, offload = sched._connectors
        offload.matched = (1024, True)
        pd.transfer_tokens = 2047
        req = SimpleNamespace(request_id="req-cleanup")

        # Probe, then abort via request_finished before update_state_after_alloc.
        assert sched.get_num_new_matched_tokens(req, 0) == (2047, True)
        assert "req-cleanup" in sched._composed_loads
        sched.request_finished(req, [])
        assert "req-cleanup" not in sched._composed_loads
        assert "req-cleanup" not in sched._composed_hit_sources

        # Probe -> hit -> re-probe -> zero match must clear stale child binding.
        req2 = SimpleNamespace(request_id="req-reprobe")
        assert sched.get_num_new_matched_tokens(req2, 0) == (2047, True)
        assert req2.request_id in sched._requests_to_connector
        offload.matched = (0, False)
        pd.transfer_tokens = 0
        assert sched.get_num_new_matched_tokens(req2, 0) == (0, False)
        assert req2.request_id not in sched._requests_to_connector

    def test_composed_load_with_real_raiden_scheduler_slices_and_releases(
        self, monkeypatch
    ):
        from vllm_torchtpu.distributed.kv_transfer import tpu_connector

        monkeypatch.setattr(
            tpu_connector.tpu_envs, "TPU_KV_RESHARD_TRANSPORT", "raiden"
        )
        monkeypatch.setattr(
            tpu_connector.tpu_envs, "TPU_RAIDEN_PREFIX_AWARE_LOAD", True
        )
        monkeypatch.setattr(tpu_connector, "_prefix_aware_load_supported", lambda: True)
        monkeypatch.setattr(
            tpu_connector.dist_utils, "get_raiden_inline_load", lambda: False
        )
        monkeypatch.setattr(tpu_connector.dist_utils, "get_kv_ips", lambda: "127.0.0.1")
        monkeypatch.setattr(tpu_connector.dist_utils, "get_kv_ports", lambda: 9100)

        cfg = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="TPUMultiConnector",
                kv_connector_module_path=(
                    "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector"
                ),
                kv_role="kv_consumer",
                kv_connector_extra_config={
                    "connectors": [
                        {
                            "kv_connector": "TPURaidenConnector",
                            "kv_connector_module_path": (
                                "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
                            ),
                            "kv_role": "kv_consumer",
                        },
                        {
                            "kv_connector": "_FakeComposableOffloadChild",
                            "kv_connector_module_path": __name__,
                            "kv_role": "kv_both",
                        },
                    ],
                },
            ),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
            cache_config=SimpleNamespace(
                block_size=128,
                enable_prefix_caching=True,
                prefix_match_unit=None,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                data_parallel_size=1,
                data_parallel_rank=0,
                prefill_context_parallel_size=1,
                pipeline_parallel_size=1,
                decode_context_parallel_size=8,
                cp_kv_cache_interleave_size=128,
            ),
            model_config=SimpleNamespace(
                architecture="MiniMaxM3SparseForCausalLM",
                hf_config=SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"]),
            ),
            speculative_config=None,
            additional_config={},
        )
        kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["l0"],
                    kv_cache_spec=SimpleNamespace(block_size=128),
                )
            ]
        )

        sched = TPUMultiConnector(cfg, KVConnectorRole.SCHEDULER, kv_cache_config)
        assert sched._composed_pair == (1, 0)
        pd_conn, offload = sched._connectors
        assert isinstance(pd_conn, tpu_connector.TPURaidenConnector)
        raiden_sched = pd_conn.connector_scheduler
        assert isinstance(raiden_sched, tpu_connector.TPURaidenConnectorScheduler)

        # Case 1: L=1024 HBM + O=2048 offload + P=999 Stage-3 suffix on 4 blocks.
        offload.matched = (2048, True)
        req_suffix = MagicMock()
        req_suffix.request_id = "real-suffix"
        req_suffix.num_prompt_tokens = 4072
        req_suffix.num_computed_tokens = 0
        req_suffix.kv_transfer_params = {
            "req_id": "real-suffix-src",
            "uuid": 101,
            "num_tokens": 4071,
            "src_controller_address": "prefill.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "p0",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 8,
            "dst_dcp_size": 8,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([50, 51, 52, 53],)

        assert sched.get_num_new_matched_tokens(req_suffix, 1024) == (3047, True)
        sched.update_state_after_alloc(req_suffix, blocks, 3047)
        assert offload.alloc_calls == [2048]
        load_meta = raiden_sched.reqs_to_load["real-suffix"]
        assert load_meta.skip_tokens == 3072
        assert load_meta.local_block_ids == [53]
        assert load_meta.num_tokens == 4071
        assert not load_meta.release_only

        # Case 2: full offload hit (O=3072 == transfer_tokens) releases prefill.
        offload.matched = (3072, True)
        req_full = MagicMock()
        req_full.request_id = "real-full"
        req_full.num_prompt_tokens = 3073
        req_full.num_computed_tokens = 0
        req_full.kv_transfer_params = {
            "req_id": "real-full-src",
            "uuid": 102,
            "num_tokens": 3072,
            "src_controller_address": "prefill.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "p0",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 8,
            "dst_dcp_size": 8,
        }
        blocks_full = MagicMock()
        blocks_full.get_block_ids.return_value = ([60, 61, 62],)

        assert sched.get_num_new_matched_tokens(req_full, 0) == (3072, True)
        sched.update_state_after_alloc(req_full, blocks_full, 3072)
        release_meta = raiden_sched.reqs_to_load["real-full"]
        assert release_meta.release_only is True
        assert release_meta.report_completion is False


def test_tpu_connector_supports_suffix_composition(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector

    conn = object.__new__(tpu_connector.TPURaidenConnector)
    conn.use_raiden = True
    conn._kv_transfer_config = SimpleNamespace(is_kv_producer=False)
    conn._stage3_transfer_groups = (SimpleNamespace(cache_group_index=0),)
    conn._stage3_mamba_group_indices = []
    monkeypatch.setattr(tpu_connector, "_use_raiden_stage3_transport", lambda: True)
    monkeypatch.setattr(tpu_connector, "_prefix_aware_load_enabled", lambda: True)
    assert conn.supports_suffix_composition is True

    # Producer, Mamba groups, multi-group, or prefix-aware off must disable it.
    conn._kv_transfer_config = SimpleNamespace(is_kv_producer=True)
    assert conn.supports_suffix_composition is False
    conn._kv_transfer_config = SimpleNamespace(is_kv_producer=False)
    conn._stage3_mamba_group_indices = [1]
    assert conn.supports_suffix_composition is False
    conn._stage3_mamba_group_indices = []
    conn._stage3_transfer_groups = (
        SimpleNamespace(cache_group_index=0),
        SimpleNamespace(cache_group_index=1),
    )
    assert conn.supports_suffix_composition is False
    conn._stage3_transfer_groups = (SimpleNamespace(cache_group_index=0),)
    monkeypatch.setattr(tpu_connector, "_prefix_aware_load_enabled", lambda: False)
    assert conn.supports_suffix_composition is False

    conn._vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
        ),
    )
    assert conn.suffix_alignment_tokens == 256
    conn._vllm_config.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1,
        decode_context_parallel_size=4,
    )
    assert conn.suffix_alignment_tokens == 512


class _PrefixMatchUnitObserverChild:
    """Records cache_config.prefix_match_unit seen during child __init__."""

    def __init__(self, vllm_config, role, kv_cache_config):
        self.seen_pmu = vllm_config.cache_config.prefix_match_unit


def test_prefix_match_unit_cleared_only_for_single_group_dcp():
    single_group = SimpleNamespace(kv_cache_groups=[SimpleNamespace()])
    multi_group = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(), SimpleNamespace()]
    )

    cfg_single = _make_composed_config(
        children=("_PrefixMatchUnitObserverChild", "_PrefixMatchUnitObserverChild"),
        dcp_size=4,
    )
    cfg_single.cache_config.prefix_match_unit = 128
    conn_single = TPUMultiConnector(cfg_single, KVConnectorRole.SCHEDULER, single_group)
    assert [c.seen_pmu for c in conn_single._connectors] == [None, None]
    assert cfg_single.cache_config.prefix_match_unit == 128  # restored

    cfg_multi = _make_composed_config(
        children=("_PrefixMatchUnitObserverChild", "_PrefixMatchUnitObserverChild"),
        dcp_size=4,
    )
    cfg_multi.cache_config.prefix_match_unit = 128
    conn_multi = TPUMultiConnector(cfg_multi, KVConnectorRole.SCHEDULER, multi_group)
    assert [c.seen_pmu for c in conn_multi._connectors] == [128, 128]
    assert cfg_multi.cache_config.prefix_match_unit == 128


def test_prefix_match_unit_preserved_when_pd_fine_prefix_enabled(monkeypatch):
    import sys

    import torch
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    monkeypatch.setenv("TPU_DCP_PD_FINE_PREFIX", "1")
    mod = sys.modules[__name__]
    monkeypatch.setattr(
        mod, "TPURaidenConnector", _PrefixMatchUnitObserverChild, raising=False
    )
    monkeypatch.setattr(
        mod,
        "TPURaidenOffloadingConnector",
        _PrefixMatchUnitObserverChild,
        raising=False,
    )
    mla_group = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                MLAAttentionSpec(
                    block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
                ),
            )
        ],
    )
    cfg = _make_composed_config(
        children=("TPURaidenConnector", "TPURaidenOffloadingConnector"),
        dcp_size=8,
    )
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.prefix_match_unit = 128
    conn = TPUMultiConnector(cfg, KVConnectorRole.SCHEDULER, mla_group)
    assert [c.seen_pmu for c in conn._connectors] == [128, 128]
    assert cfg.cache_config.prefix_match_unit == 128

    # Unsupported child connector fails closed and clears prefix_match_unit.
    cfg_unsupported = _make_composed_config(
        children=("_PrefixMatchUnitObserverChild", "TPURaidenOffloadingConnector"),
        dcp_size=8,
    )
    cfg_unsupported.cache_config.enable_prefix_caching = True
    cfg_unsupported.cache_config.prefix_match_unit = 128
    conn_unsupported = TPUMultiConnector(
        cfg_unsupported, KVConnectorRole.SCHEDULER, mla_group
    )
    assert [c.seen_pmu for c in conn_unsupported._connectors] == [None, None]
    assert cfg_unsupported.cache_config.prefix_match_unit == 128

    # Non-FullAttentionManager group must still clear prefix_match_unit so
    # children agree with EngineCore's fallback to block-aligned hashes.
    swa_group = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                SlidingWindowSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.bfloat16,
                    sliding_window=256,
                ),
            )
        ],
    )
    conn_swa = TPUMultiConnector(cfg, KVConnectorRole.SCHEDULER, swa_group)
    assert [c.seen_pmu for c in conn_swa._connectors] == [None, None]
    assert cfg.cache_config.prefix_match_unit == 128


def test_composed_alignment_includes_pcp_size():
    # block_size=128 * max(pcp=2, dcp=1) -> 256-token logical block boundary.
    sched = TPUMultiConnector(
        _make_composed_config(block_size=128, pcp_size=2, dcp_size=1),
        KVConnectorRole.SCHEDULER,
        MagicMock(),
    )
    assert sched._composed_logical_block_tokens == 256
    pd, offload = sched._connectors
    offload.matched = (128, True)  # multiple of block_size, NOT block_size*pcp
    pd.transfer_tokens = 1024
    req = SimpleNamespace(request_id="req-pcp-unaligned")
    assert sched.get_num_new_matched_tokens(req, 0) == (1024, True)
    assert pd.matched_calls[-1] == 0


def test_worker_barrier_handles_failed_without_finished_and_second_child_failure():
    worker = TPUMultiConnector(
        _make_composed_config(),
        KVConnectorRole.WORKER,
        MagicMock(),
    )
    pd, offload = worker._connectors
    meta = TPUMultiKVConnectorMetadata(
        metadata=(KVConnectorMetadata(), KVConnectorMetadata()),
        extra_async_recvs={
            "r-fail-only": 1,
            "r-second-fail": 1,
            "r-second-fail-only": 1,
        },
    )
    worker.bind_connector_metadata(meta)

    # Step 1: r-fail-only reports failed_recving WITHOUT finished_recving on PD;
    # r-second-fail and r-second-fail-only succeed on offload first.
    pd.next_results = KVConnectorTransferResults(failed_recving={"r-fail-only"})
    offload.next_results = KVConnectorTransferResults(
        finished_recving={"r-second-fail", "r-second-fail-only"}
    )
    res1 = worker.get_transfer_results(set())
    assert res1.finished_recving == set()
    assert res1.failed_recving == set()

    # Step 2: offload finishes r-fail-only; PD fails r-second-fail (both sets)
    # and r-second-fail-only (failed_recving only).
    offload.next_results = KVConnectorTransferResults(finished_recving={"r-fail-only"})
    pd.next_results = KVConnectorTransferResults(
        finished_recving={"r-second-fail"},
        failed_recving={"r-second-fail", "r-second-fail-only"},
    )
    res2 = worker.get_transfer_results(set())
    assert res2.finished_recving == {
        "r-fail-only",
        "r-second-fail",
        "r-second-fail-only",
    }
    assert res2.failed_recving == {
        "r-fail-only",
        "r-second-fail",
        "r-second-fail-only",
    }
    assert not worker._extra_async_recvs
    assert not worker._deferred_finished_recving
    assert not worker._deferred_failed_recving


class _TieredChild(_FakeOffloadChild):
    """Test child implementing TieredExternalPrefixProbe + ExternalPrefixEligibility."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.tiers = (2048, 4096)
        self.probeable = True

    def has_probeable_external_prefix(self, request, num_local_tokens):
        return self.probeable

    def peek_external_prefix_tokens_by_tier(self, request, num_local_tokens):
        return self.tiers

    def peek_external_prefix_tokens(self, request, num_local_tokens):
        return sum(self.tiers)


def test_multi_connector_forwards_tiered_probe_and_eligibility():
    cfg = _make_vllm_config(
        kv_role="kv_producer", children=("_TieredChild", "_TieredChild")
    )
    conn = TPUMultiConnector(cfg, KVConnectorRole.SCHEDULER, MagicMock())
    c0, c1 = conn._connectors
    # Equal total (6144): tie breaks in favor of fewer remote tokens (c1: 1024 vs 4096).
    c0.tiers = (2048, 4096)
    c1.tiers = (5120, 1024)
    assert conn.peek_external_prefix_tokens_by_tier(object(), 0) == (5120, 1024)
    # Eligibility returns False only when every probe child reports False.
    c0.probeable = False
    c1.probeable = True
    assert conn.has_probeable_external_prefix(object(), 0) is True
    c1.probeable = False
    assert conn.has_probeable_external_prefix(object(), 0) is False
