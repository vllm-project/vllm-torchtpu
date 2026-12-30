# SPDX-License-Identifier: Apache-2.0
"""Where fused EP MoE v2's ragged activation gather applies."""

import pytest

from vllm_torchtpu.compilation import moe_preprocessing

SERVED = {
    "MOE_FUSED_EP_PREPROCESS_BACKEND": "native",
    "MOE_FUSED_EP_V2_PLAN_KERNEL": "1",
    # The last of a repeated flag wins, as libtpu reads it.
    "LIBTPU_INIT_ARGS": (
        "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144 "
        "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0"
    ),
}


@pytest.fixture
def topology(monkeypatch):
    marker = object()
    monkeypatch.setattr(moe_preprocessing, "mesh_topology", lambda mesh: marker)
    moe_preprocessing.ragged_gather_topology.cache_clear()
    yield marker
    moe_preprocessing.ragged_gather_topology.cache_clear()


@pytest.mark.cpu_test
def test_applies_under_the_served_native_configuration(monkeypatch, topology):
    for name, value in SERVED.items():
        monkeypatch.setenv(name, value)
    assert moe_preprocessing.ragged_gather_topology(object()) is topology


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "name, value",
    [
        ("MOE_FUSED_EP_V2_RAGGED_DISPATCH", "0"),
        ("MOE_FUSED_EP_PREPROCESS_BACKEND", "topology"),
        ("MOE_FUSED_EP_V2_PLAN_KERNEL", "0"),
        ("MOE_FUSED_EP_V2_EARLY_ACTIVATION_AG", "0"),
        ("LIBTPU_INIT_ARGS", ""),
    ],
)
def test_does_not_apply_outside_it(monkeypatch, topology, name, value):
    for served_name, served_value in SERVED.items():
        monkeypatch.setenv(served_name, served_value)
    monkeypatch.setenv(name, value)
    assert moe_preprocessing.ragged_gather_topology(object()) is None
