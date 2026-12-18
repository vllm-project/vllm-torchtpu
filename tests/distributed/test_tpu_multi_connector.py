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
from unittest.mock import MagicMock, patch

import pytest
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu.core.pp_chunk_scheduler import SCHEDULER_CLS
from vllm_torchtpu.distributed.kv_transfer import tpu_multi_connector
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import TPUMultiConnector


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


class TestTPUMultiConnectorSchedulerHooks:
    """The scheduler-side hooks the connector forwards to its children, which
    the pipeline chunk scheduler's prefix-aware admission calls."""

    @staticmethod
    def _multi(*children, producer_divergent_hits=True):
        connector = object.__new__(TPUMultiConnector)
        connector._connectors = list(children)
        connector._producer_divergent_hits = producer_divergent_hits
        return connector

    def test_divergent_hits_claimed_when_any_child_supports_them(self):
        producer = SimpleNamespace(supports_divergent_local_hybrid_hits=False)
        offload = SimpleNamespace(supports_divergent_local_hybrid_hits=True)

        assert self._multi(producer, offload).supports_divergent_local_hybrid_hits
        assert not self._multi(producer).supports_divergent_local_hybrid_hits

    def test_divergent_hit_resolved_by_first_child_with_an_answer(self):
        disagg = SimpleNamespace()
        declines = SimpleNamespace(resolve_divergent_local_hit_tokens=lambda *a: None)
        offload = SimpleNamespace(
            resolve_divergent_local_hit_tokens=MagicMock(return_value=256)
        )
        later = SimpleNamespace(
            resolve_divergent_local_hit_tokens=MagicMock(return_value=128)
        )

        multi = self._multi(disagg, declines, offload, later)
        assert multi.resolve_divergent_local_hit_tokens("req", 512, 128, 128) == 256
        offload.resolve_divergent_local_hit_tokens.assert_called_once_with(
            "req", 512, 128, 128
        )
        # The first answer is taken: a later child is not asked.
        later.resolve_divergent_local_hit_tokens.assert_not_called()
        assert (
            self._multi(disagg).resolve_divergent_local_hit_tokens("req", 512, 128, 128)
            is None
        )

    def test_external_hit_estimate_is_the_largest_child_estimate(self):
        asked = []

        def child(answer):
            def estimate(req, n):
                asked.append((req, n))
                return answer(n)

            return SimpleNamespace(estimate_external_hit_tokens=estimate)

        children = [
            SimpleNamespace(),
            child(lambda n: 0),
            child(lambda n: n + 128),
            child(lambda n: 64),
        ]
        request = object()

        assert self._multi(*children).estimate_external_hit_tokens(request, 256) == 384
        # Each estimating child is asked once, with the request itself.
        assert asked == [(request, 256)] * 3
        assert (
            self._multi(SimpleNamespace()).estimate_external_hit_tokens("req", 256) == 0
        )

    def test_external_hit_estimate_takes_the_largest_wherever_it_is(self):
        small = SimpleNamespace(estimate_external_hit_tokens=lambda req, n: 64)
        large = SimpleNamespace(estimate_external_hit_tokens=lambda req, n: 512)

        assert self._multi(small, large).estimate_external_hit_tokens("req", 0) == 512
        assert self._multi(large, small).estimate_external_hit_tokens("req", 0) == 512

    def test_transfer_polls_merge_into_one_output_shaped_like_the_echo(self):
        first_meta, third_meta = object(), object()
        first = SimpleNamespace(
            poll_and_complete_transfers=MagicMock(
                return_value=KVConnectorOutput(
                    finished_recving={"a"}, kv_connector_worker_meta=first_meta
                )
            )
        )
        nothing = SimpleNamespace(poll_and_complete_transfers=lambda idle: None)
        third = SimpleNamespace(
            poll_and_complete_transfers=MagicMock(
                return_value=KVConnectorOutput(
                    finished_recving={"b"}, kv_connector_worker_meta=third_meta
                )
            )
        )

        multi = self._multi(first, SimpleNamespace(), nothing, third)
        output = multi.poll_and_complete_transfers(True)
        assert output.finished_recving == {"a", "b"}
        meta = output.kv_connector_worker_meta
        assert isinstance(meta, MultiKVConnectorWorkerMetadata)
        assert meta.metadata == (
            first_meta,
            None,
            None,
            third_meta,
        )
        first.poll_and_complete_transfers.assert_called_once_with(True)
        third.poll_and_complete_transfers.assert_called_once_with(True)
        idle_multi = self._multi(SimpleNamespace(), nothing)
        assert idle_multi.poll_and_complete_transfers(False) is None

    def test_a_store_only_poll_is_returned_with_the_callers_idle_flag(self):
        """A child whose poll finished only stores (no request finished
        receiving) still has its metadata returned in its slot, and each
        child is asked with the caller's idle flag."""
        store_meta = object()
        stores = SimpleNamespace(
            poll_and_complete_transfers=MagicMock(
                return_value=KVConnectorOutput(
                    finished_recving=set(), kv_connector_worker_meta=store_meta
                )
            )
        )
        nothing = SimpleNamespace(
            poll_and_complete_transfers=MagicMock(return_value=None)
        )

        output = self._multi(nothing, stores).poll_and_complete_transfers(False)
        assert output is not None
        assert output.finished_recving == set()
        assert output.kv_connector_worker_meta.metadata == (None, store_meta)
        nothing.poll_and_complete_transfers.assert_called_once_with(False)
        stores.poll_and_complete_transfers.assert_called_once_with(False)

    def test_the_merged_poll_reaches_each_child_as_the_echo_does(self):
        """Applied through upstream's MultiConnector.update_connector_output,
        the scheduler's single call, each child gets its own metadata."""
        seen = []

        def child(meta):
            return SimpleNamespace(
                poll_and_complete_transfers=lambda idle: (
                    None
                    if meta is None
                    else KVConnectorOutput(
                        finished_recving={"r1"}, kv_connector_worker_meta=meta
                    )
                ),
                update_connector_output=lambda out: seen.append(
                    (out.kv_connector_worker_meta, set(out.finished_recving))
                ),
            )

        meta = object()
        multi = self._multi(child(None), child(meta))
        multi.update_connector_output(multi.poll_and_complete_transfers(False))
        assert seen == [(None, {"r1"}), (meta, {"r1"})]


class TestProducerDivergentHitsOption:
    """producer_divergent_hits is opt-in: unset, upstream's every-child rule
    decides, which on a producer is False (the transfer child never loads)."""

    @staticmethod
    def _config(kv_role, option, pp=8, scheduler_cls=SCHEDULER_CLS, section=None):
        """By default the engine of a prefill leg that sets the option: a
        pipeline whose platform installed the pipeline chunk scheduler, with
        ``tpu_pp_scheduler.prefix_aware``."""
        cfg = _make_vllm_config(kv_role, children=("_IncapableChild", "_CapableChild"))
        if option is not None:
            cfg.kv_transfer_config.kv_connector_extra_config[
                "producer_divergent_hits"
            ] = option
        cfg.parallel_config = SimpleNamespace(pipeline_parallel_size=pp)
        cfg.scheduler_config.scheduler_cls = scheduler_cls
        cfg.additional_config = {
            "tpu_pp_scheduler": {"prefix_aware": True} if section is None else section
        }
        return cfg

    @pytest.mark.parametrize(
        ("kv_role", "option", "expected"),
        [
            ("kv_producer", None, False),
            ("kv_producer", False, False),
            ("kv_producer", True, True),
            # kv_both is a producer too (is_kv_producer).
            ("kv_both", True, True),
            # A consumer keeps upstream's rule: every child must agree.
            ("kv_consumer", False, False),
            ("kv_consumer", None, False),
        ],
    )
    def test_capability(self, kv_role, option, expected):
        connector = TPUMultiConnector(
            self._config(kv_role, option), KVConnectorRole.SCHEDULER, MagicMock()
        )
        assert connector.supports_divergent_local_hybrid_hits is expected

    def test_the_option_is_refused_on_a_consumer(self):
        """On a consumer the option would do nothing (Knob hygiene: an
        explicit value that cannot work raises), refused before upstream's
        __init__ builds the children."""
        with (
            patch.object(
                MultiConnector, "__init__", side_effect=AssertionError("built")
            ),
            pytest.raises(
                ValueError,
                match=r"\['producer_divergent_hits'\] applies to a KV producer, "
                "not to kv_role 'kv_consumer'",
            ),
        ):
            TPUMultiConnector(
                self._config("kv_consumer", True),
                KVConnectorRole.SCHEDULER,
                MagicMock(),
            )

    @pytest.mark.parametrize(
        ("engine", "runs"),
        [
            # One pipeline stage: the platform installs no pipeline scheduler.
            ({"pp": 1, "scheduler_cls": None}, "does not run the pipeline"),
            # Another scheduler class on a pipeline.
            (
                {
                    "scheduler_cls": (
                        "vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler"
                    )
                },
                "does not run the pipeline",
            ),
            # The pipeline chunk scheduler without the prefix-aware admission.
            ({"section": {}}, "without prefix_aware"),
            ({"section": {"prefix_aware": False}}, "without prefix_aware"),
        ],
    )
    @pytest.mark.parametrize(
        "role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER]
    )
    def test_the_option_is_refused_without_the_resolving_scheduler(
        self, engine, runs, role
    ):
        """Only the pipeline chunk scheduler's prefix-aware admission asks the
        offloading child how much of a divergent hit to keep. Elsewhere vLLM
        starts the host-tier lookup at the full-attention hit the option
        reports, and a miss there recomputes blocks the host tier holds, so
        the option is refused before upstream's __init__ builds the
        children."""
        with (
            patch.object(
                MultiConnector, "__init__", side_effect=AssertionError("built")
            ),
            pytest.raises(
                ValueError,
                match=r"\['producer_divergent_hits'\] needs the pipeline chunk "
                r"scheduler with additional_config\.tpu_pp_scheduler\."
                rf"prefix_aware.*this engine .*{runs}",
            ),
        ):
            TPUMultiConnector(
                self._config("kv_producer", True, **engine), role, MagicMock()
            )

    @pytest.mark.parametrize("option", [None, False])
    def test_without_the_option_any_scheduler_is_accepted(self, option):
        connector = TPUMultiConnector(
            self._config("kv_producer", option, pp=1, scheduler_cls=None, section={}),
            KVConnectorRole.SCHEDULER,
            MagicMock(),
        )
        assert not connector.supports_divergent_local_hybrid_hits

    @pytest.mark.parametrize("value", ["true", 1, "1"])
    def test_option_must_be_a_json_boolean(self, value):
        # Refused before upstream's __init__ builds the children.
        with (
            patch.object(
                MultiConnector, "__init__", side_effect=AssertionError("built")
            ),
            pytest.raises(ValueError, match="producer_divergent_hits"),
        ):
            TPUMultiConnector(
                self._config("kv_producer", value),
                KVConnectorRole.SCHEDULER,
                MagicMock(),
            )
