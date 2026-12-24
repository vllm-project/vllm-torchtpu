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

import os

import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import tpu_info
from vllm_torchtpu.tpu_info import (
    ChipScanError,
    TpuChip,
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


def _host(monkeypatch, functions, unreadable=()):
    """A host whose TPU compute VFIO groups are `functions`, (group, bdf) pairs,
    and whose `unreadable` groups have no readable sysfs entry."""
    functions = list(functions)
    monkeypatch.setattr(
        tpu_info,
        "list_vfio_tpu_compute_functions",
        lambda: (list(functions), list(unreadable)),
    )


def test_the_observed_v6e_host_is_ordered_by_pci_address(monkeypatch):
    _host(monkeypatch, enumerate(_V6E_8T))

    chips = scan_chips()

    assert [chip.bdf for chip in chips] == _V6E_8T
    assert tuple(pci_order(chips)) == _V6E_8T_ORDER


def test_chips_are_indexed_in_the_string_order_of_their_groups(monkeypatch):
    """Group 10 sorts before group 9, as in libtpu's own path match."""
    _host(
        monkeypatch,
        [(8, "0000:00:06.0"), (9, "0000:00:05.0"), (10, "0000:00:04.0")],
    )

    chips = scan_chips()

    assert [(chip.index, chip.group) for chip in chips] == [
        (0, "10"),
        (1, "8"),
        (2, "9"),
    ]
    assert pci_order(chips) == [0, 2, 1]


def test_several_functions_per_chip_are_left_alone(monkeypatch):
    """tpu7x: a rank's device is a core there, so whole chips are not ordered."""
    _host(
        monkeypatch,
        [
            (0, "0000:00:05.1"),
            (1, "0000:00:05.0"),
            (2, "0000:00:04.1"),
            (3, "0000:00:04.0"),
        ],
    )

    assert pci_order(scan_chips()) is None


def test_a_host_without_tpu_compute_groups_changes_nothing(monkeypatch):
    _host(monkeypatch, [])
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() is None
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()


def test_an_unparseable_address_fails_the_ordering():
    with pytest.raises(ChipScanError):
        pci_order([TpuChip(index=0, group="0", bdf="not-a-bdf")])


@pytest.mark.parametrize("local_rank, device", [(0, 2), (1, 1), (2, 3), (3, 0)])
def test_tp4_on_the_8_chip_host_takes_one_trays_chips_in_pci_order(local_rank, device):
    assert (
        pci_ordered_device(position=local_rank, slice_size=4, order=_V6E_8T_ORDER)
        == device
    )


def test_a_second_server_at_an_offset_takes_the_other_tray():
    # TPU_LOCAL_RANK_OFFSET=4: its ranks sit at positions 4..7 of the host.
    order = (2, 1, 3, 0, 7, 5, 6, 4)

    assert [
        pci_ordered_device(position=4 + r, slice_size=4, order=order) for r in range(4)
    ] == [7, 5, 6, 4]


@pytest.mark.parametrize("position, device", [(0, 2), (1, 1), (3, 0)])
def test_a_one_chip_slice_takes_its_chip_in_pci_order(position, device):
    # A TP1 engine, or a TP1 replica of dense data parallel.
    assert (
        pci_ordered_device(position=position, slice_size=1, order=_V6E_8T_ORDER)
        == device
    )


@pytest.mark.parametrize(
    "order",
    # Two chip orders seen on ct6e-standard-8t (2x4) pods.
    [(2, 1, 3, 0, 6, 4, 5, 7), (2, 1, 3, 6, 4, 5, 0, 7)],
)
@pytest.mark.parametrize(
    "slice_sizes",
    [
        # Four one-chip slices (dense DP2 x TP1 and two TP1 engines), then TP4
        # at TPU_LOCAL_RANK_OFFSET=4.
        (1, 1, 1, 1, 4),
        (4, 1, 1, 2),
        (2, 2, 4),
        (1,) * 8,
    ],
)
def test_servers_at_disjoint_positions_share_no_chip(order, slice_sizes):
    """Servers side by side on the host, each a slice of some of its chips at
    the positions after the previous server's: each worker takes the chip at
    its position of the PCI address order, so every chip goes to one worker."""
    chips = []
    start = 0
    for size in slice_sizes:
        chips += [
            pci_ordered_device(position=start + r, slice_size=size, order=order)
            for r in range(size)
        ]
        start += size

    # The positions run 0..7 across the servers, so the chips are the order.
    assert chips == list(order)
    assert len(set(chips)) == len(chips)


@pytest.mark.parametrize(
    "kwargs",
    [
        # The whole host: TP8 keeps the binding it has always had.
        {"position": 0, "slice_size": 8},
        # A position the host has no chip for.
        {"position": 9, "slice_size": 4},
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

    assert pci_ordered_device(position=0, slice_size=4, order=_V6E_8T_ORDER) is None


def test_an_index_order_that_is_the_pci_order_changes_nothing():
    # Part of the host (4 of 8 chips), so only the order itself keeps chip r.
    order = tuple(range(8))

    assert pci_ordered_device(position=1, slice_size=4, order=order) is None


def _warnings(monkeypatch):
    """The warnings tpu_info logs from here on."""
    messages = []
    monkeypatch.setattr(
        tpu_info.logger,
        "warning",
        lambda message, *args, **kwargs: messages.append(message % args),
    )
    return messages


def test_a_host_whose_chips_cannot_be_ordered_changes_nothing(monkeypatch):
    _host(monkeypatch, [(0, "0000:00:04.0"), (1, "not-a-bdf")])
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    messages = _warnings(monkeypatch)
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() is None
        assert pci_ordered_device(position=0, slice_size=4) is None
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()
    assert len(messages) == 1 and "'not-a-bdf' is not a PCI address" in messages[0]


@pytest.mark.parametrize(
    ("readable", "unreadable"),
    [
        # One group: the chips after it would each move up one index.
        pytest.param([g for g in range(8) if g != 2], [2], id="one_group"),
        # Every group: nothing is known to be a chip.
        pytest.param([], list(range(8)), id="every_group"),
    ],
)
def test_an_unreadable_group_keeps_the_index_order_and_warns(
    monkeypatch, readable, unreadable
):
    _host(monkeypatch, [(g, _V6E_8T[g]) for g in readable], unreadable)
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    messages = _warnings(monkeypatch)
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() is None
        assert pci_ordered_device(position=0, slice_size=4) is None
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()
    assert len(messages) == 1
    assert f"{len(unreadable)} VFIO group(s)" in messages[0]
    assert f"{len(readable)} other group(s)" in messages[0]


def test_this_hosts_chips_are_scanned_into_the_pci_order(monkeypatch):
    _host(monkeypatch, enumerate(_V6E_8T))
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() == _V6E_8T_ORDER
        assert pci_ordered_device(position=0, slice_size=4) == 2
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()


@pytest.mark.parametrize(
    ("accel_paths", "expected"),
    [
        # TPU accel devices: the index order is kept and the scan is not used.
        pytest.param(["/dev/accel0"], None, id="accel_device"),
        # A directory belongs to another driver, not to a TPU: still scanned.
        pytest.param(["/dev/accel"], _V6E_8T_ORDER, id="accel_directory"),
        pytest.param(["/dev/accel", "/dev/accel0"], None, id="both"),
    ],
)
def test_only_accel_devices_keep_the_index_order(monkeypatch, accel_paths, expected):
    real_isdir = os.path.isdir
    _host(monkeypatch, enumerate(_V6E_8T))
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: list(accel_paths))
    monkeypatch.setattr(
        tpu_info.os.path,
        "isdir",
        lambda path: path == "/dev/accel" or real_isdir(path),
    )
    tpu_info.get_ordered_chip_ids.cache_clear()
    try:
        assert tpu_info.get_ordered_chip_ids() == expected
    finally:
        tpu_info.get_ordered_chip_ids.cache_clear()
