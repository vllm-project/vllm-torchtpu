#!/usr/bin/env python3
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

"""Run a command with the host's TPU chips handed to local ranks tray by tray.

Usage: tpu_tray_order.py [--count N] [--print-only] [-- <command> [args...]]

A worker of local rank r takes chip r, by libtpu's index, unless
VLLM_TPU_DEVICE_ORDER names another. libtpu indexes the chips in the sorted
order of their /dev/vfio/<group> paths, and on a VM of two 4-chip trays
(ct6e-standard-8t, 2x4) the guest's PCI probing can interleave the group
numbers across the trays, differently on each boot. Chips 0..3 are then not
one 2x2 tray, which a TP4 slice with a "2,2,1" topology needs.

This sorts the chips by (NUMA node, PCI address), which puts each tray's chips
together, prints what it found, sets VLLM_TPU_DEVICE_ORDER to the first N
(--count; all of them by default) and runs the command.

The ordering is tpu-inference's tpu_info.get_ordered_chip_ids()
(tpu-inference #4000). Stdlib only: it runs in the pod before anything else.
"""

import argparse
import glob
import os
import re
import sys

_GOOGLE_PCI_VENDOR_ID = 0x1AE0
_PCI_BDF_RE = re.compile(
    r"^(?:([0-9a-fA-F]+):)?([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-9a-fA-F]+)$"
)


class ChipScanError(RuntimeError):
    """The host's chips could not be read well enough to order them."""


def _parse_bdf(bdf: str) -> tuple[int, int, int, int]:
    match = _PCI_BDF_RE.match(bdf)
    if not match:
        return (0, 0, 0, 0)
    domain, bus, slot, func = match.groups()
    return (
        int(domain, 16) if domain else 0,
        int(bus, 16),
        int(slot, 16),
        int(func, 16),
    )


def scan_chips(
    vfio_glob: str = "/dev/vfio/[0-9]*",
    iommu_root: str = "/sys/kernel/iommu_groups",
    pci_root: str = "/sys/bus/pci/devices",
) -> list[dict]:
    """The TPU chips under /dev/vfio, in libtpu's index order.

    Each is {"index", "group", "bdf", "numa"}; "index" is the position among
    the TPU entries of the sorted paths, which is the number TPU_VISIBLE_CHIPS
    takes.
    """
    chips: list[dict] = []
    # A string sort, as libtpu's own path match does: group 10 is before 9.
    for path in sorted(glob.glob(vfio_glob)):
        group = os.path.basename(path)
        if not group.isdigit() or not os.access(path, os.R_OK):
            continue
        devices_dir = os.path.join(iommu_root, group, "devices")
        try:
            devices = sorted(os.listdir(devices_dir))
        except OSError as e:
            raise ChipScanError(f"cannot list {devices_dir}: {e}") from e
        if not devices:
            raise ChipScanError(f"{devices_dir} is empty")
        bdf = devices[0]
        try:
            with open(os.path.join(pci_root, bdf, "vendor"), encoding="utf-8") as f:
                if int(f.read().strip(), 16) != _GOOGLE_PCI_VENDOR_ID:
                    continue
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            raise ChipScanError(f"cannot read the vendor of {bdf}: {e}") from e
        numa = 0
        try:
            with open(os.path.join(pci_root, bdf, "numa_node"), encoding="utf-8") as f:
                numa = max(0, int(f.read().strip()))
        except (OSError, ValueError):
            pass
        chips.append({"index": len(chips), "group": group, "bdf": bdf, "numa": numa})
    return chips


def tray_order(chips: list[dict]) -> list[int]:
    """libtpu chip indices sorted by (NUMA node, PCI address)."""
    slot_numa: dict[tuple[int, int, int], int] = {}
    for chip in chips:
        slot_numa.setdefault(_parse_bdf(chip["bdf"])[:3], chip["numa"])
    if len(slot_numa) < len(chips):
        # Several VFs per chip (tpu7x): libtpu indexes one per
        # (domain, bus, slot), in sorted order.
        slots = sorted(
            (slot_numa[slot], slot, index)
            for index, slot in enumerate(sorted(slot_numa))
        )
        return [index for _, _, index in slots]
    ordered = sorted(
        (chip["numa"], _parse_bdf(chip["bdf"]), chip["index"]) for chip in chips
    )
    return [index for _, _, index in ordered]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=0, help="chips to hand out")
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command and not args.print_only:
        parser.error("no command to run")

    if glob.glob("/dev/accel*"):
        print("tpu_tray_order: /dev/accel* devices, nothing to reorder", flush=True)
        order: list[int] = []
    else:
        try:
            chips = scan_chips()
        except ChipScanError as e:
            print(f"tpu_tray_order: ERROR: {e}", file=sys.stderr)
            return 2
        if not chips:
            print("tpu_tray_order: ERROR: no TPU chip under /dev/vfio", file=sys.stderr)
            return 2
        order = tray_order(chips)
        print("tpu_tray_order: chips in libtpu's index order:")
        for chip in chips:
            print(
                f"tpu_tray_order:   chip {chip['index']}: /dev/vfio/{chip['group']}"
                f" pci={chip['bdf']} numa={chip['numa']}"
            )
        if args.count:
            if args.count > len(order):
                print(
                    f"tpu_tray_order: ERROR: --count {args.count} but the host has "
                    f"{len(order)} chip(s)",
                    file=sys.stderr,
                )
                return 2
            order = order[: args.count]
        same = order == list(range(len(order)))
        print(
            "tpu_tray_order: tray order "
            + ",".join(map(str, order))
            + (
                " (the index order: this run changes nothing)"
                if same
                else " (not the index order)"
            ),
            flush=True,
        )

    if args.print_only:
        return 0
    if order:
        chosen = ",".join(map(str, order))
        os.environ["VLLM_TPU_DEVICE_ORDER"] = chosen
        print(f"tpu_tray_order: VLLM_TPU_DEVICE_ORDER={chosen}", flush=True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
