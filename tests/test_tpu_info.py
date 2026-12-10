# SPDX-License-Identifier: Apache-2.0
"""GCE metadata timeout and TPU_SKIP_MDS_QUERY behavior in tpu_info and env_override."""

import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest
import requests


def _import_tpu_info_without_heavy_deps(monkeypatch):
    """Import vllm_torchtpu.tpu_info without requiring jax or vllm installed."""
    for mod in list(sys.modules):
        if mod in ("vllm_torchtpu.tpu_info", "vllm_torchtpu.logger"):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    # Stub jax.experimental.pallas.tpu and vllm_torchtpu.logger if absent so
    # these unit tests run cleanly on CPU hosts without TPU packages.
    if "jax.experimental.pallas.tpu" not in sys.modules:
        jax_mod = types.ModuleType("jax")
        exp_mod = types.ModuleType("jax.experimental")
        pallas_mod = types.ModuleType("jax.experimental.pallas")
        pltpu_mod = types.ModuleType("jax.experimental.pallas.tpu")

        class _ChipVersion:
            TPU_7X = "7x"

            def __new__(cls, name: str):
                if name == "7x":
                    return cls.TPU_7X
                raise ValueError(name)

        pltpu_mod.ChipVersion = _ChipVersion
        pallas_mod.tpu = pltpu_mod
        exp_mod.pallas = pallas_mod
        jax_mod.experimental = exp_mod
        monkeypatch.setitem(sys.modules, "jax", jax_mod)
        monkeypatch.setitem(sys.modules, "jax.experimental", exp_mod)
        monkeypatch.setitem(sys.modules, "jax.experimental.pallas", pallas_mod)
        monkeypatch.setitem(sys.modules, "jax.experimental.pallas.tpu", pltpu_mod)

    logger_mod = types.ModuleType("vllm_torchtpu.logger")
    logger_mod.init_logger = lambda _name: MagicMock()
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.logger", logger_mod)

    return importlib.import_module("vllm_torchtpu.tpu_info")


def _import_env_override_without_heavy_deps(monkeypatch):
    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", "true")
    monkeypatch.delitem(sys.modules, "vllm_torchtpu.env_override", raising=False)
    return importlib.import_module("vllm_torchtpu.env_override")


@pytest.mark.parametrize("skip_val", ["true", "1", "yes"])
def test_get_tpu_metadata_skips_http_when_mds_disabled(monkeypatch, skip_val):
    tpu_info = _import_tpu_info_without_heavy_deps(monkeypatch)
    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", skip_val)
    mock_get = MagicMock()
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)

    assert tpu_info.get_tpu_metadata("instance-id") is None
    mock_get.assert_not_called()


def test_get_tpu_metadata_passes_explicit_timeout(monkeypatch):
    tpu_info = _import_tpu_info_without_heavy_deps(monkeypatch)
    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    resp = MagicMock(status_code=200, text="tpu7x-8")
    mock_get = MagicMock(return_value=resp)
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)

    assert tpu_info.get_tpu_metadata("accelerator-type") == "tpu7x-8"
    mock_get.assert_called_once_with(
        f"{tpu_info.GCE_TPU_ACCELERATOR_ENDPOINT}accelerator-type",
        headers=tpu_info.GCE_TPU_HEADERS,
        timeout=tpu_info.GCE_TPU_METADATA_TIMEOUT_SECS,
    )


def test_get_tpu_metadata_handles_timeout_gracefully(monkeypatch):
    tpu_info = _import_tpu_info_without_heavy_deps(monkeypatch)
    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    mock_get = MagicMock(side_effect=requests.Timeout("connect timed out"))
    monkeypatch.setattr(tpu_info.requests, "get", mock_get)

    assert tpu_info.get_tpu_metadata("instance-id") is None
    mock_get.assert_called_once()


def test_tpu_info_helpers_safe_when_mds_disabled_and_envs_unset(monkeypatch):
    tpu_info = _import_tpu_info_without_heavy_deps(monkeypatch)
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
    env_override = _import_env_override_without_heavy_deps(monkeypatch)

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
        timeout=env_override._GCE_METADATA_TIMEOUT_SECS,
    )
