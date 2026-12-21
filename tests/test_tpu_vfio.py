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
"""Unit tests for VFIO TPU detection, tpu_info helpers, and env_override fallback."""

import contextlib
import io
import logging
import os
import stat
import sys
import types

import pytest
from jax._src import hardware_utils
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import env_override, tpu_info, tpu_vfio

_V6E_PCI_IDS = ("0x1ae0", "0x006f")
_TPU7X_PCI_IDS = ("0x1ae0", "0x0076")
_NIC_PCI_IDS = ("0x15b3", "0xa2dc")


@pytest.fixture(autouse=True)
def _reset_num_chips_override():
    tpu_info.reset_num_chips_override()
    yield
    tpu_info.reset_num_chips_override()


@contextlib.contextmanager
def _captured_warnings(module_name: str = tpu_vfio.__name__):
    """Collect the WARNING and above messages that ``module_name`` logs.

    Not pytest's `caplog`, which can miss them: vLLM's dictConfig sets
    `propagate=False` on the `vllm` logger, so its records do not reach the
    root logger. Other modules' records are left out, so a test can assert
    that the target module logged nothing.
    """
    messages: list[str] = []
    handler = logging.Handler(logging.WARNING)
    handler.addFilter(logging.Filter(f"vllm.{module_name}"))
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("vllm")
    old_level = logger.level
    # Another test may have raised the level or called logging.disable();
    # either drops the record before any handler runs.
    old_disable = logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logging.disable(logging.NOTSET)
    try:
        yield messages
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logging.disable(old_disable)


def _open_pci_ids_by_group(pci_ids_by_group):
    """An `open_sysfs_fn` serving each IOMMU group's (vendor, device) IDs."""

    def _open(path: str):
        group = int(path.split("/sys/kernel/iommu_groups/")[1].split("/")[0])
        vendor, device = pci_ids_by_group[group]
        return io.StringIO(f"{vendor if path.endswith('/vendor') else device}\n")

    return _open


def _patch_vfio_fs(
    monkeypatch,
    *,
    vfio_entries,
    iommu_devices_fn,
    open_sysfs_fn,
    stat_fn=None,
    access_fn=None,
    exists_fn=None,
    readlink_fn=None,
    iommu_groups=None,
):
    """Fake `/dev/vfio` and `/sys/kernel/iommu_groups` for `tpu_vfio`.

    `vfio_entries=None` and `iommu_groups=None` make the listing of the
    respective directory raise `FileNotFoundError`.
    """
    real_stat = os.stat
    real_access = os.access
    real_listdir = os.listdir
    real_exists = os.path.exists
    real_readlink = os.readlink
    real_open = open

    def _stat(path, *args, **kwargs):
        s = os.fspath(path)
        if isinstance(s, str) and s.startswith("/dev/vfio/"):
            if stat_fn is not None:
                return stat_fn(s)
            return types.SimpleNamespace(st_mode=stat.S_IFCHR | 0o660)
        return real_stat(path, *args, **kwargs)

    def _access(path, mode, *args, **kwargs):
        s = os.fspath(path)
        if isinstance(s, str) and s.startswith("/dev/vfio/"):
            return access_fn(s, mode) if access_fn is not None else True
        return real_access(path, mode, *args, **kwargs)

    def _listdir(path="."):
        s = os.fspath(path)
        for root, entries in (
            ("/dev/vfio", vfio_entries),
            ("/sys/kernel/iommu_groups", iommu_groups),
        ):
            if s == root:
                if entries is None:
                    raise FileNotFoundError(2, "No such file or directory", root)
                return list(entries)
        if isinstance(s, str) and s.startswith("/sys/kernel/iommu_groups/"):
            return iommu_devices_fn(s)
        return real_listdir(path)

    def _exists(path):
        s = os.fspath(path)
        if isinstance(s, str) and s.startswith("/sys/kernel/iommu_groups/"):
            return exists_fn(s) if exists_fn is not None else False
        return real_exists(path)

    def _readlink(path, *args, **kwargs):
        s = os.fspath(path)
        if (
            readlink_fn is not None
            and isinstance(s, str)
            and s.startswith("/sys/kernel/iommu_groups/")
        ):
            return readlink_fn(s)
        return real_readlink(path, *args, **kwargs)

    def _open(file, *args, **kwargs):
        s = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ""
        if isinstance(s, str) and s.startswith("/sys/kernel/iommu_groups/"):
            return open_sysfs_fn(s)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(tpu_vfio.os, "stat", _stat)
    monkeypatch.setattr(tpu_vfio.os, "access", _access)
    monkeypatch.setattr(tpu_vfio.os, "listdir", _listdir)
    monkeypatch.setattr(tpu_vfio.os.path, "exists", _exists)
    monkeypatch.setattr(tpu_vfio.os, "readlink", _readlink)
    monkeypatch.setattr("builtins.open", _open)


def test_get_num_chips_ignores_dev_accel_directory(monkeypatch):
    real_isdir = os.path.isdir
    monkeypatch.setattr(
        tpu_info.glob, "glob", lambda pattern: ["/dev/accel", "/dev/accel0"]
    )
    monkeypatch.setattr(
        tpu_info.os.path,
        "isdir",
        lambda path: (
            True
            if path == "/dev/accel"
            else (False if str(path).startswith("/dev/accel") else real_isdir(path))
        ),
    )
    assert tpu_info.get_num_chips() == 1

    # When only /dev/accel directory exists (e.g. NVIDIA DRM accel), fall back to VFIO.
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: ["/dev/accel"])
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x0076\n"
        ),
    )
    assert tpu_info.get_num_chips() == 2


def test_get_num_chips_filters_mixed_vfio_devices_without_cap(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    pci_ids_by_group = {
        **{g: ("0x1ae0", "0x0076") for g in range(8)},
        **{g: ("0x1ae0", "0x0075") for g in range(8, 12)},
        12: ("0x1ae0", "0x0077"),
        13: ("0x1ae0", "0x0078"),
        14: ("0x1ae0", "0x001f"),
        15: ("0x15b3", "0xa2dc"),
        16: ("0x1ae0", "0x0076"),
        17: ("0x1ae0", "0x0076"),
    }

    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=[str(i) for i in range(18)] + ["vfio"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=_open_pci_ids_by_group(pci_ids_by_group),
        stat_fn=lambda s: types.SimpleNamespace(
            st_mode=(stat.S_IFREG if s == "/dev/vfio/17" else stat.S_IFCHR) | 0o660
        ),
        access_fn=lambda s, _: s != "/dev/vfio/16",
    )
    assert tpu_info.get_num_chips() == 8

    # Genuine >8 accessible TPU VF devices are not capped at 8.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=[str(i) for i in range(12)],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x0076\n"
        ),
    )
    assert tpu_info.get_num_chips() == 12


def test_get_num_chips_excludes_sriov_pf_and_mgmt_vf(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    sriov_bdfs = {
        0: "0000:10:00.0",  # PF (has virtfn0)
        1: "0000:10:00.1",  # virtfn0 -> compute
        2: "0000:10:00.2",  # virtfn1 -> compute
        3: "0000:10:00.3",  # virtfn2 -> ICI management
    }
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=[str(i) for i in range(4)],
        iommu_devices_fn=lambda s: [
            sriov_bdfs[int(s.split("/iommu_groups/")[1].split("/")[0])]
        ],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x0076\n"
        ),
        exists_fn=lambda s: (
            s.endswith("0000:10:00.0/virtfn0")
            or (s.endswith("/physfn") and not s.endswith("0000:10:00.0/physfn"))
        ),
        readlink_fn=lambda s: (
            "../0000:10:00.1" if s.endswith("/virtfn0") else "../0000:10:00.2"
        ),
    )
    with _captured_warnings() as messages:
        assert tpu_info.get_num_chips() == 2
    assert messages == []
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    assert tpu_info.get_tpu_type() == "tpu7x"

    # Only bare-metal-verified 0x0076 carries a per-PF cap; GCE/GKE guest VMs
    # (e.g. v6e / 0x006f without physfn in sysfs) count all compute VFs.
    assert tpu_vfio.TPU_VFIO_MAX_APP_VFS_PER_PF == {"0x0076": 2}
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1", "2", "3"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x006f\n"
        ),
    )
    with _captured_warnings() as messages:
        assert tpu_info.get_num_chips() == 4
    assert messages == []
    assert tpu_info.get_tpu_type() == "v6e"


def _group_of(sysfs_path: str) -> int:
    return int(sysfs_path.split("/iommu_groups/")[1].split("/")[0])


def test_compute_functions_are_the_groups_get_num_chips_counts(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    pci_ids_by_group = {
        0: _V6E_PCI_IDS,
        1: _NIC_PCI_IDS,
        2: _V6E_PCI_IDS,
        3: ("0x1ae0", "0x001f"),  # a Google device that is no TPU
        4: _V6E_PCI_IDS,  # not writable
        5: _V6E_PCI_IDS,  # not a char device
        10: _V6E_PCI_IDS,
    }
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["10", "vfio", *(str(g) for g in range(6))],
        iommu_devices_fn=lambda s: [f"0000:00:{_group_of(s):02x}.0"],
        open_sysfs_fn=_open_pci_ids_by_group(pci_ids_by_group),
        stat_fn=lambda s: types.SimpleNamespace(
            st_mode=(stat.S_IFREG if s == "/dev/vfio/5" else stat.S_IFCHR) | 0o660
        ),
        access_fn=lambda s, _: s != "/dev/vfio/4",
    )

    functions, unreadable = tpu_vfio.list_vfio_tpu_compute_functions()

    assert functions == [
        (0, "0000:00:00.0"),
        (2, "0000:00:02.0"),
        (10, "0000:00:0a.0"),
    ]
    assert unreadable == []
    assert tpu_info.get_num_chips() == len(functions)
    assert [chip.group for chip in tpu_info.scan_chips()] == ["0", "10", "2"]


def test_compute_functions_exclude_sriov_pf_and_mgmt_vf(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    sriov_bdfs = {
        0: "0000:10:00.0",  # PF (has virtfn0)
        1: "0000:10:00.1",  # virtfn0 -> compute
        2: "0000:10:00.2",  # virtfn1 -> compute
        3: "0000:10:00.3",  # virtfn2 -> ICI management
    }
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=[str(i) for i in range(4)],
        iommu_devices_fn=lambda s: [sriov_bdfs[_group_of(s)]],
        open_sysfs_fn=_open_pci_ids_by_group(dict.fromkeys(range(4), _TPU7X_PCI_IDS)),
        exists_fn=lambda s: (
            s.endswith("0000:10:00.0/virtfn0")
            or (s.endswith("/physfn") and not s.endswith("0000:10:00.0/physfn"))
        ),
        readlink_fn=lambda s: (
            "../0000:10:00.1" if s.endswith("/virtfn0") else "../0000:10:00.2"
        ),
    )

    functions, unreadable = tpu_vfio.list_vfio_tpu_compute_functions()

    assert functions == [(1, "0000:10:00.1"), (2, "0000:10:00.2")]
    assert unreadable == []
    assert tpu_info.get_num_chips() == len(functions)


def test_compute_functions_report_the_groups_sysfs_hides(monkeypatch):
    """A group whose sysfs entry cannot be read may be a chip, so it is
    reported, and the chips are not indexed without it."""
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])

    def _unreadable(path):
        raise PermissionError(13, "Permission denied", path)

    # One group of a v6e host: its vendor file cannot be read.
    open_ids = _open_pci_ids_by_group(dict.fromkeys(range(8), _V6E_PCI_IDS))
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=[str(g) for g in range(8)],
        iommu_devices_fn=lambda s: [f"0000:00:{_group_of(s):02x}.0"],
        open_sysfs_fn=lambda s: _unreadable(s) if _group_of(s) == 2 else open_ids(s),
    )
    functions, unreadable = tpu_vfio.list_vfio_tpu_compute_functions()
    assert [group for group, _ in functions] == [0, 1, 3, 4, 5, 6, 7]
    assert unreadable == [2]
    with pytest.raises(tpu_info.ChipScanError, match=r"1 VFIO group\(s\) \(2\)"):
        tpu_info.scan_chips()

    # Every group: the count falls back to the accessible groups.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1"],
        iommu_devices_fn=_unreadable,
        open_sysfs_fn=_unreadable,
    )
    assert tpu_info.get_num_chips() == 2
    assert tpu_vfio.list_vfio_tpu_compute_functions() == ([], [0, 1])
    with pytest.raises(tpu_info.ChipScanError):
        tpu_info.scan_chips()

    # No /dev/vfio at all: nothing to report.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=None,
        iommu_devices_fn=_unreadable,
        open_sysfs_fn=_unreadable,
    )
    assert tpu_vfio.list_vfio_tpu_compute_functions() == ([], [])
    assert tpu_info.scan_chips() == []


class _FailOnUse:
    def __getattr__(self, name: str):
        raise AssertionError(f"logger.{name} must not be used")


def test_get_num_chips_warns_for_unverified_sriov_vf_layout(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    # get_num_chips() also runs while vLLM resolves its platform, before
    # vllm.distributed.parallel_state can be imported.
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", None)
    # A bare-metal host of a generation with no verified application VF count:
    # every VF sits under a physfn, and all of them count as compute devices.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1", "2", "3"],
        iommu_devices_fn=lambda _: ["0000:10:00.1"],
        open_sysfs_fn=_open_pci_ids_by_group(dict.fromkeys(range(4), _V6E_PCI_IDS)),
        exists_fn=lambda s: s.endswith("/physfn"),
    )
    with _captured_warnings() as messages:
        assert tpu_info.get_num_chips() == 4
    assert len(messages) == 1
    assert "0x006f have no verified SR-IOV application VF count" in messages[0]

    # env_override detects the type before libtpu may load, and the first log
    # call imports vllm, so detection has to stay silent on this layout too.
    monkeypatch.setattr(tpu_vfio, "logger", _FailOnUse())
    assert tpu_vfio.detect_vfio_tpu_type() == "v6e"


@pytest.mark.parametrize(
    ("vfio_entries", "iommu_groups", "expected"),
    [
        pytest.param(None, ["7"], "v6e", id="dev_vfio_missing"),
        pytest.param(["vfio"], ["7"], "v6e", id="dev_vfio_has_no_group"),
        pytest.param(["vfio", "3"], ["3", "7"], "v6e", id="dev_vfio_has_no_tpu_group"),
        pytest.param(["3"], None, None, id="no_tpu_group_and_iommu_groups_missing"),
        pytest.param(None, None, None, id="dev_vfio_and_iommu_groups_missing"),
    ],
)
def test_detect_vfio_tpu_type_scans_iommu_groups_without_a_vfio_tpu_group(
    monkeypatch, vfio_entries, iommu_groups, expected
):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=vfio_entries,
        iommu_groups=iommu_groups,
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=_open_pci_ids_by_group({3: _NIC_PCI_IDS, 7: _V6E_PCI_IDS}),
    )
    assert tpu_vfio.detect_vfio_tpu_type() == expected
    # A TPU group that is not bound to VFIO names the type but is not usable.
    assert tpu_info.get_num_chips() == 0


def test_get_num_chips_excluded_tpu_group_disables_unknown_id_fallback(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    # A process that reaches only a TPU7x management VF and the physical
    # function: the recognized, excluded VF shows these are not the compute
    # devices of a new generation, so the unknown-ID fallback must not count
    # them.
    bdf_by_group = {0: "0000:10:00.3", 1: "0000:10:00.0"}
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1"],
        iommu_devices_fn=lambda s: [
            bdf_by_group[int(s.split("/iommu_groups/")[1].split("/")[0])]
        ],
        open_sysfs_fn=_open_pci_ids_by_group(
            {0: _TPU7X_PCI_IDS, 1: ("0x1ae0", "0x0075")}
        ),
        exists_fn=lambda s: s.endswith("0000:10:00.3/physfn"),
        readlink_fn=lambda s: (
            "../0000:10:00.1" if s.endswith("/virtfn0") else "../0000:10:00.2"
        ),
    )
    with _captured_warnings() as messages:
        assert tpu_info.get_num_chips() == 0
    assert messages == []


def test_get_num_chips_unreadable_sysfs_fallback_vs_inaccessible_vfio(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])

    def _raise_missing_sysfs(_: str):
        raise OSError("missing sysfs")

    # Accessible /dev/vfio char devices with hidden/unreadable sysfs fall back
    # to the legacy count of accessible numeric entries.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1", "vfio"],
        iommu_devices_fn=_raise_missing_sysfs,
        open_sysfs_fn=lambda s: io.StringIO("0x1ae0\n"),
    )
    assert tpu_info.get_num_chips() == 2

    # When the process cannot read/write ANY /dev/vfio/<g> group, return 0
    # (distinct from unreadable sysfs) while detect_vfio_tpu_type() still reads
    # sysfs without requiring /dev/vfio R/W access.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x0076\n"
        ),
        access_fn=lambda _s, _m: False,
    )
    assert tpu_info.get_num_chips() == 0
    assert tpu_vfio.detect_vfio_tpu_type() == "tpu7x"


def test_get_num_chips_unknown_google_pci_id_warns_and_falls_back(monkeypatch):
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: [])
    # get_num_chips() also runs while vLLM resolves its platform, before
    # vllm.distributed.parallel_state can be imported.
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", None)
    # Unrecognized Google PCI IDs (including 0x0056 / plc, which has no public
    # name in JAX) are not misclassified and fall back to legacy VFIO count.
    for device_id in ("0x0099", "0x0056"):
        _patch_vfio_fs(
            monkeypatch,
            vfio_entries=["0", "1", "2", "3"],
            iommu_devices_fn=lambda _: ["0000:00:04.0"],
            open_sysfs_fn=lambda s, dev_id=device_id: io.StringIO(
                "0x1ae0\n" if s.endswith("/vendor") else f"{dev_id}\n"
            ),
        )
        assert tpu_vfio.detect_vfio_tpu_type() is None
        with _captured_warnings() as messages:
            assert tpu_info.get_num_chips() == 4
        assert len(messages) == 1
        assert device_id in messages[0]

    # Readable non-Google sysfs (e.g. NVIDIA GPU) still returns 0 with no fallback.
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0", "1"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x10de\n" if s.endswith("/vendor") else "0x2330\n"
        ),
    )
    assert tpu_info.get_num_chips() == 0


def test_get_num_chips_honors_tpu_num_chips_override(monkeypatch):
    # get_num_chips() also runs while vLLM resolves its platform, before
    # vllm.distributed.parallel_state can be imported.
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", None)
    monkeypatch.setattr(tpu_info.glob, "glob", lambda pattern: ["/dev/accel0"])
    monkeypatch.setattr(tpu_info.os.path, "isdir", lambda path: False)
    monkeypatch.setattr(tpu_info, "count_vfio_tpu_chips", lambda: 2)

    cfg = types.SimpleNamespace(additional_config={tpu_info.TPU_NUM_CHIPS_KEY: 4})
    assert tpu_info.configure_num_chips(cfg) == 4

    with _captured_warnings(tpu_info.__name__) as messages:
        assert tpu_info.get_num_chips() == 4
        assert tpu_info.get_num_chips() == 4

    assert len(messages) == 1
    assert tpu_info.TPU_NUM_CHIPS_KEY in messages[0]
    assert "4" in messages[0]
    assert "/dev/accel*" in messages[0]
    assert "/dev/vfio*" in messages[0]

    # None is a no-op so callers without a VllmConfig keep the active setting.
    assert tpu_info.configure_num_chips(None) == 4
    assert tpu_info.get_num_chips() == 4

    # An explicit None or omitted key restores auto-detection.
    assert (
        tpu_info.configure_num_chips(
            types.SimpleNamespace(additional_config={tpu_info.TPU_NUM_CHIPS_KEY: None})
        )
        is None
    )
    assert tpu_info.get_num_chips() == 1

    assert (
        tpu_info.configure_num_chips(types.SimpleNamespace(additional_config={}))
        is None
    )
    assert tpu_info.get_num_chips() == 1

    for bad_value in ("four", True, False, 0, -1, 2.5):
        bad_cfg = types.SimpleNamespace(
            additional_config={tpu_info.TPU_NUM_CHIPS_KEY: bad_value}
        )
        with pytest.raises(ValueError, match=tpu_info.TPU_NUM_CHIPS_KEY):
            tpu_info.parse_num_chips_override(bad_cfg)
        with pytest.raises(ValueError, match=tpu_info.TPU_NUM_CHIPS_KEY):
            tpu_info.configure_num_chips(bad_cfg)


def test_env_override_sc_offload_resolves_vfio_tpu_type(monkeypatch):
    monkeypatch.delenv("SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES", raising=False)
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.setattr(
        env_override,
        "_fetch_tpu_type_from_metadata",
        lambda: pytest.fail(
            "GCE metadata should not be queried when VFIO detects type"
        ),
    )
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x0076\n"
        ),
        access_fn=lambda _s, _m: False,
    )
    assert (
        env_override._resolve_sc_offload_threshold_bytes()
        == env_override._TPU_VMEM_BYTES_PER_TENSOR_CORE["tpu7x"]
    )


@pytest.mark.parametrize("env_value", ["", "   "])
def test_empty_env_var_falls_through_to_vfio_in_tpu_info_and_env_override(
    monkeypatch, env_value: str
):
    monkeypatch.delenv("SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES", raising=False)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", env_value)
    monkeypatch.setattr(
        tpu_info,
        "get_tpu_metadata",
        lambda key="": pytest.fail(
            f"GCE metadata ({key!r}) should not be queried when VFIO detects type"
        ),
    )
    monkeypatch.setattr(
        env_override,
        "_fetch_tpu_type_from_metadata",
        lambda: pytest.fail(
            "GCE metadata should not be queried when VFIO detects type"
        ),
    )
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=_open_pci_ids_by_group({0: _V6E_PCI_IDS}),
        access_fn=lambda _s, _m: False,
    )
    tpu_info.get_chip_version.cache_clear()
    try:
        assert tpu_info.get_tpu_type() == "v6e"
        assert tpu_info.get_chip_version() is pltpu.ChipVersion.TPU_V6E
        assert (
            env_override._resolve_sc_offload_threshold_bytes()
            == env_override._TPU_VMEM_BYTES_PER_TENSOR_CORE["v6e"]
        )
    finally:
        tpu_info.get_chip_version.cache_clear()


def test_resolve_tpu_type_precedence_metadata_fallback_and_log_free(monkeypatch):
    monkeypatch.setattr(tpu_vfio, "logger", _FailOnUse())

    # Explicit env var wins over VFIO and GCE metadata, and is stripped.
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", " tpu7x-8\n")
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0"],
        iommu_devices_fn=lambda _: pytest.fail(
            "VFIO should not be queried when TPU_ACCELERATOR_TYPE is set"
        ),
        open_sysfs_fn=_open_pci_ids_by_group({0: _V6E_PCI_IDS}),
    )
    assert (
        tpu_vfio.resolve_tpu_type(
            lambda: pytest.fail(
                "GCE metadata should not be queried when TPU_ACCELERATOR_TYPE is set"
            )
        )
        == "tpu7x-8"
    )

    # Empty env var with no VFIO/IOMMU devices falls back to GCE metadata.
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "")
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=None,
        iommu_groups=None,
        iommu_devices_fn=lambda _: [],
        open_sysfs_fn=_open_pci_ids_by_group({}),
    )
    assert tpu_vfio.resolve_tpu_type(lambda: " v5litepod-8\n") == "v5litepod-8"
    for empty_metadata in (None, "", "   "):
        assert tpu_vfio.resolve_tpu_type(lambda val=empty_metadata: val) is None

    seen_keys: list[str] = []

    def _fake_metadata(key: str = "") -> str:
        seen_keys.append(key)
        return "v5litepod-8"

    monkeypatch.setattr(tpu_info, "get_tpu_metadata", _fake_metadata)
    assert tpu_info.get_tpu_type() == "v5litepod-8"
    assert seen_keys == ["accelerator-type"]


@pytest.mark.parametrize(
    ("accelerator_type", "expected_cores"),
    [
        ("v5e-8", 1),
        ("v5litepod-8", 1),
        ("v6e-8", 1),
        ("tpu8t", 1),
        ("v5p-8", 2),
        ("tpu7x", 2),
    ],
)
def test_get_num_cores_per_chip_matches_jax_chip_version(
    monkeypatch, accelerator_type: str, expected_cores: int
):
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", accelerator_type)
    assert tpu_info.get_num_cores_per_chip() == expected_cores


def test_pci_device_id_table_matches_jax():
    jax_device_ids = hardware_utils._TPU_PCI_DEVICE_IDS
    # 0x0056 (plc) has no public accelerator type, so it stays out of the table.
    assert set(tpu_vfio.TPU_PCI_DEVICE_ID_TO_TYPE) == set(jax_device_ids) - {"0x0056"}
    for device_id, tpu_type in tpu_vfio.TPU_PCI_DEVICE_ID_TO_TYPE.items():
        jax_version = jax_device_ids[device_id]
        assert tpu_info.parse_chip_version(tpu_type) is tpu_info.parse_chip_version(
            jax_version.name
        )


def test_get_chip_version_resolves_tpu8t_from_vfio(monkeypatch):
    tpu_info.get_chip_version.cache_clear()
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    _patch_vfio_fs(
        monkeypatch,
        vfio_entries=["0"],
        iommu_devices_fn=lambda _: ["0000:00:04.0"],
        open_sysfs_fn=lambda s: io.StringIO(
            "0x1ae0\n" if s.endswith("/vendor") else "0x007c\n"
        ),
        access_fn=lambda _s, _m: False,
    )
    try:
        assert tpu_info.get_chip_version() is pltpu.ChipVersion.TPU_8T
    finally:
        tpu_info.get_chip_version.cache_clear()
