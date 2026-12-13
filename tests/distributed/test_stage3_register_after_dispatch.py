# SPDX-License-Identifier: Apache-2.0
"""A Stage-3 producer's send registrations held back until the step's forwards
are dispatched (TPU_RAIDEN_STAGE3_REGISTER_AFTER_DISPATCH)."""

from unittest.mock import MagicMock, patch

import pytest

from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    SendMeta,
    TPUConnectorMetadata,
)

from .test_tpu_connector import _MOD, _make_raiden_worker

from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (  # isort: skip
    TPUConnector,
)


def _metadata(*ahead: bool) -> TPUConnectorMetadata:
    meta = TPUConnectorMetadata()
    for i, registered_ahead in enumerate(ahead):
        meta.reqs_to_send[f"r{i}"] = SendMeta(
            uuid=100 + i,
            local_block_ids=[i],
            expiration_time=0.0,
            registered_ahead=registered_ahead,
        )
    return meta


def _producer():
    worker = _make_raiden_worker(is_producer=True)
    worker.vllm_config.speculative_config = None
    worker._ensure_raiden_transfer_engine = MagicMock()
    worker._raiden_stage3_enabled = MagicMock(return_value=True)
    worker.register_stage3_sends = MagicMock()
    return worker


def test_worker_holds_sends_only_when_all_were_published_ahead():
    worker = _producer()
    ahead = _metadata(True, True)
    assert worker.process_send_load(ahead, hold_stage3_sends=True) is ahead
    worker.register_stage3_sends.assert_not_called()

    # A send published at its finish is registered now, with the others.
    mixed = _metadata(True, False)
    assert worker.process_send_load(mixed, hold_stage3_sends=True) is None
    worker.register_stage3_sends.assert_called_once_with(mixed)

    # Without the hold every registration runs here, as before.
    worker.register_stage3_sends.reset_mock()
    assert worker.process_send_load(ahead) is None
    worker.register_stage3_sends.assert_called_once_with(ahead)

    # A step with no sends holds nothing.
    worker.register_stage3_sends.reset_mock()
    empty = _metadata()
    assert worker.process_send_load(empty, hold_stage3_sends=True) is None
    worker.register_stage3_sends.assert_called_once_with(empty)


def test_worker_registration_dispatches_to_the_admission_path():
    """Held or not, a send reaches the registration it reached inline."""
    worker = _make_raiden_worker(is_producer=True)
    helpers = (
        "_register_stage3_request_blocks_dsv4",
        "_register_stage3_request_row_spans",
        "_register_stage3_request_blocks",
    )
    meta = _metadata(True)
    for dsv4, glm, called in ((True, False, 0), (False, True, 1), (False, False, 2)):
        for name in helpers:
            setattr(worker, name, MagicMock())
        with (
            patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=dsv4),
            patch(f"{_MOD}._use_raiden_glm_admission", return_value=glm),
            patch(f"{_MOD}._uses_tp_stage3_source", return_value=False),
        ):
            worker.register_stage3_sends(meta)
        for i, name in enumerate(helpers):
            mock = getattr(worker, name)
            if i == called:
                mock.assert_called_once_with(meta)
            else:
                mock.assert_not_called()


def _connector(worker) -> TPUConnector:
    connector = object.__new__(TPUConnector)
    connector.use_raiden = True
    connector.connector_worker = worker
    connector._held_stage3_sends = None
    return connector


def test_connector_registers_held_sends_once_after_dispatch():
    worker = MagicMock()
    held = _metadata(True)
    worker.process_send_load.return_value = held
    connector = _connector(worker)
    connector._connector_metadata = held
    with (
        patch(f"{_MOD}.dist_utils.get_stage3_register_after_dispatch", lambda: True),
        patch(f"{_MOD}.get_pp_group", return_value=MagicMock(is_last_rank=True)),
    ):
        connector.start_load_kv(None)
    assert worker.process_send_load.call_args.kwargs["hold_stage3_sends"] is True
    worker.register_stage3_sends.assert_not_called()

    connector.register_held_sends()
    connector.register_held_sends()
    worker.register_stage3_sends.assert_called_once_with(held)


@pytest.mark.parametrize("flush", ["start_load_kv", "get_finished"])
def test_connector_never_drops_held_sends(flush):
    """A step that skips the runner's call still registers its sends before
    the next step's connector work and before the finish poll."""
    worker = MagicMock()
    held = _metadata(True)
    worker.process_send_load.return_value = held
    connector = _connector(worker)
    connector._connector_metadata = held
    calls = []
    worker.register_stage3_sends.side_effect = lambda m: calls.append(("register", m))
    worker.get_finished.side_effect = lambda ids: (
        calls.append(("get_finished",))
        or (
            set(),
            set(),
        )
    )
    with (
        patch(f"{_MOD}.dist_utils.get_stage3_register_after_dispatch", lambda: True),
        patch(f"{_MOD}.get_pp_group", return_value=MagicMock(is_last_rank=True)),
    ):
        connector.start_load_kv(None)
        if flush == "start_load_kv":
            worker.process_send_load.return_value = None
            connector.start_load_kv(None)
        else:
            connector.get_finished(set())
    assert calls[0] == ("register", held)


def test_earlier_pipeline_stages_register_before_the_forward():
    """Only the last stage holds: an earlier stage's registration stays ahead
    of its forward, ordered before the finish by the pipeline itself."""
    worker = MagicMock()
    connector = _connector(worker)
    connector._connector_metadata = _metadata(True)
    with (
        patch(f"{_MOD}.dist_utils.get_stage3_register_after_dispatch", lambda: True),
        patch(f"{_MOD}.get_pp_group", return_value=MagicMock(is_last_rank=False)),
    ):
        connector.start_load_kv(None)
    assert "hold_stage3_sends" not in worker.process_send_load.call_args.kwargs
    assert connector._held_stage3_sends is None
