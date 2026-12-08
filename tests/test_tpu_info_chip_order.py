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
"""Tests for the chip ordering in tpu_info.py (see the comment above scan_chips)."""

import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import tpu_info
from vllm_torchtpu.tpu_info import (
    ChipScanError,
    pci_order,
    pci_ordered_device,
    scan_chips,
)

# The PCI addresses of libtpu's chips 0..7 on a ct6e-standard-8t (2x4) host
# whose first four chips are out of address order.
_V6E_8T = [
    "0000:00:0e.0",
    "0000:00:0c.0",
    "0000:00:0b.0",
    "0000:00:0d.0",
    "0000:80:00.0",
    "0000:80:01.0",
    "0000:80:02.0",
    "0000:80:03.0",
]
_V6E_8T_ORDER = (2, 1, 3, 0, 4, 5, 6, 7)


@pytest.fixture(autouse=True)
def chip_version(monkeypatch):
    """The host is a v6e unless a test sets another generation."""

    def set_version(version):
        monkeypatch.setattr(tpu_info, "get_chip_version", lambda: version)

    set_version(pltpu.ChipVersion.TPU_V6E)
    return set_version


def _host(tmp_path, devices, vendor="0x1ae0"):
    """A fake /dev/vfio, iommu_groups and PCI tree: {group: bdf or [bdf...]}."""
    vfio = tmp_path / "vfio"
    vfio.mkdir()
    (vfio / "vfio").touch()  # the control node, which is not a chip
    for group, bdfs in devices.items():
        (vfio / str(group)).touch()
        for bdf in [bdfs] if isinstance(bdfs, str) else bdfs:
            (tmp_path / "iommu" / str(group) / "devices" / bdf).mkdir(parents=True)
            pci = tmp_path / "pci" / bdf
            pci.mkdir(parents=True, exist_ok=True)
            (pci / "vendor").write_text(vendor + "\n", encoding="utf-8")
    return {
        "vfio_glob": str(vfio / "[0-9]*"),
        "iommu_root": str(tmp_path / "iommu"),
        "pci_root": str(tmp_path / "pci"),
    }


def test_the_observed_v6e_host_is_ordered_by_pci_address(tmp_path):
    chips = scan_chips(**_host(tmp_path, dict(enumerate(_V6E_8T))))

    assert [chip["bdf"] for chip in chips] == _V6E_8T
    assert tuple(pci_order(chips)) == _V6E_8T_ORDER


def test_chips_are_indexed_in_the_string_order_of_their_groups(tmp_path):
    """Group 10 sorts before group 9, as in libtpu's own path match."""
    chips = scan_chips(
        **_host(tmp_path, {9: "0000:00:05.0", 10: "0000:00:04.0", 8: "0000:00:06.0"})
    )

    assert [(chip["index"], chip["group"]) for chip in chips] == [
        (0, "10"),
        (1, "8"),
        (2, "9"),
    ]
    assert pci_order(chips) == [0, 2, 1]


def test_a_device_of_another_vendor_is_not_a_chip(tmp_path):
    paths = _host(tmp_path, {0: "0000:00:05.0", 1: "0000:00:04.0"})
    (tmp_path / "pci" / "0000:00:05.0" / "vendor").write_text("0x8086\n")

    assert [chip["bdf"] for chip in scan_chips(**paths)] == ["0000:00:04.0"]


def test_several_functions_per_chip_are_left_alone(tmp_path):
    """tpu7x: a rank's device is a core there, so whole chips are not ordered."""
    chips = scan_chips(
        **_host(
            tmp_path,
            {
                0: "0000:00:05.1",
                1: "0000:00:05.0",
                2: "0000:00:04.1",
                3: "0000:00:04.0",
            },
        )
    )

    assert pci_order(chips) is None


def test_a_group_without_devices_fails_the_scan(tmp_path):
    paths = _host(tmp_path, {0: "0000:00:05.0"})
    (tmp_path / "vfio" / "1").touch()

    with pytest.raises(ChipScanError):
        scan_chips(**paths)


def test_an_unparseable_address_fails_the_ordering():
    with pytest.raises(ChipScanError):
        pci_order([{"index": 0, "group": "0", "bdf": "not-a-bdf"}])


@pytest.mark.parametrize("local_rank, device", [(0, 2), (1, 1), (2, 3), (3, 0)])
def test_tp4_on_the_8_chip_host_takes_one_trays_chips_in_pci_order(local_rank, device):
    assert (
        pci_ordered_device(
            local_rank=local_rank, local_world_size=4, order=_V6E_8T_ORDER
        )
        == device
    )


def test_a_second_server_at_an_offset_takes_the_other_tray():
    # TPU_LOCAL_RANK_OFFSET=4: the binding's rank and world size include it.
    order = (2, 1, 3, 0, 7, 5, 6, 4)

    assert [
        pci_ordered_device(
            local_rank=4 + r, local_world_size=8, local_rank_offset=4, order=order
        )
        for r in range(4)
    ] == [7, 5, 6, 4]


@pytest.mark.parametrize(
    "kwargs",
    [
        # The whole host: TP8 keeps the binding it has always had.
        {"local_rank": 0, "local_world_size": 8},
        # Data parallel: the workers pick their chips elsewhere.
        {"local_rank": 0, "local_world_size": 4, "dp_size": 2},
        # A rank the host has no chip for.
        {"local_rank": 9, "local_world_size": 4},
    ],
)
def test_the_native_binding_is_kept(kwargs):
    assert pci_ordered_device(order=_V6E_8T_ORDER, **kwargs) is None


@pytest.mark.parametrize(
    "version",
    [v for v in pltpu.ChipVersion if v is not pltpu.ChipVersion.TPU_V6E],
    ids=str,
)
def test_only_v6e_takes_the_pci_order(chip_version, version):
    chip_version(version)

    assert (
        pci_ordered_device(local_rank=0, local_world_size=4, order=_V6E_8T_ORDER)
        is None
    )


def test_an_index_order_that_is_the_pci_order_changes_nothing():
    assert pci_ordered_device(local_rank=1, local_world_size=4, order=(0, 1, 2, 3)) is (
        None
    )


def test_a_host_whose_chips_cannot_be_ordered_changes_nothing(monkeypatch):
    def failing_scan():
        raise ChipScanError("no sysfs")

    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    monkeypatch.setattr(tpu_info, "scan_chips", failing_scan)
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() is None
        assert pci_ordered_device(local_rank=0, local_world_size=4) is None
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()


def test_this_hosts_chips_are_scanned_into_the_pci_order(monkeypatch, tmp_path):
    paths = _host(tmp_path, dict(enumerate(_V6E_8T)))
    real_glob = tpu_info.glob.glob
    monkeypatch.setattr(
        tpu_info.glob,
        "glob",
        lambda pattern: [] if pattern == "/dev/accel*" else real_glob(pattern),
    )
    monkeypatch.setattr(tpu_info, "scan_chips", lambda: scan_chips(**paths))
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() == _V6E_8T_ORDER
        assert pci_ordered_device(local_rank=0, local_world_size=4) == 2
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()


def test_accel_devices_keep_the_index_order(monkeypatch):
    def unexpected_scan():
        raise AssertionError("an accel host is not scanned")

    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: ["/dev/accel0"])
    monkeypatch.setattr(tpu_info, "scan_chips", unexpected_scan)
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() is None
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()
