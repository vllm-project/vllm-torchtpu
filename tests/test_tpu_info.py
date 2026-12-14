# SPDX-License-Identifier: Apache-2.0
"""GCE metadata timeout and TPU_SKIP_MDS_QUERY behavior in tpu_info and env_override."""

from unittest.mock import MagicMock

import pytest
import requests

from vllm_torchtpu import env_override, tpu_info


@pytest.mark.parametrize("skip_val", ["true", "1", "yes"])
def test_get_tpu_metadata_skips_http_when_mds_disabled(monkeypatch, skip_val):
    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", skip_val)
    mock_get = MagicMock()
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)

    assert tpu_info.get_tpu_metadata("instance-id") is None
    mock_get.assert_not_called()


def test_get_tpu_metadata_passes_explicit_timeout(monkeypatch):
    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    resp = MagicMock(status_code=200, text="tpu7x-8")
    mock_get = MagicMock(return_value=resp)
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)

    assert tpu_info.get_tpu_metadata("accelerator-type") == "tpu7x-8"
    mock_get.assert_called_once_with(
        f"{tpu_info.GCE_TPU_ACCELERATOR_ENDPOINT}accelerator-type",
        headers=tpu_info.GCE_TPU_HEADERS,
        timeout=2.0,
    )


def test_get_tpu_metadata_handles_timeout_gracefully(monkeypatch):
    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    mock_get = MagicMock(side_effect=requests.Timeout("connect timed out"))
    mock_logger = MagicMock()
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)
    monkeypatch.setattr(tpu_info, "logger", mock_logger)

    assert tpu_info.get_tpu_metadata("instance-id") is None
    mock_get.assert_called_once()
    mock_logger.error.assert_called_once()


def test_tpu_info_helpers_safe_when_mds_disabled_and_envs_unset(monkeypatch):
    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", "true")
    monkeypatch.delenv("TPU_NAME", raising=False)
    monkeypatch.delenv("TPU_WORKER_ID", raising=False)
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    mock_get = MagicMock()
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)

    assert tpu_info.get_node_name() is None
    assert tpu_info.get_node_worker_id() == 0
    assert tpu_info.get_tpu_type() is None
    assert tpu_info.get_num_cores_per_chip() == 2
    mock_get.assert_not_called()


def test_env_override_metadata_probe_respects_skip_and_timeout(monkeypatch):
    mock_get = MagicMock()
    monkeypatch.setattr(requests, "get", mock_get)

    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", "true")
    assert env_override._fetch_tpu_type_from_metadata() is None
    mock_get.assert_not_called()

    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    mock_get.return_value = MagicMock(status_code=200, text="tpu7x-16")
    assert env_override._fetch_tpu_type_from_metadata() == "tpu7x-16"
    mock_get.assert_called_once_with(
        "http://metadata.google.internal/computeMetadata/v1/"
        "instance/attributes/accelerator-type",
        headers={"Metadata-Flavor": "Google"},
        timeout=2.0,
    )
