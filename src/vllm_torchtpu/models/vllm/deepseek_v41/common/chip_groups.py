# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The EP mesh's ranks grouped by chip, for work split over a chip's cores."""

from functools import cache

# Single character: torch_tpu's local-shape helper iterates a spec entry.
_AXIS = "d"

Groups = tuple[tuple[int, ...], ...]


def chip_groups(devices) -> Groups:
    """Mesh indices of the devices on each chip, ascending, chips in order."""
    chips: dict[tuple[int, ...], list[int]] = {}
    for index, device in enumerate(devices):
        chips.setdefault(tuple(device.coords), []).append(index)
    groups = tuple(tuple(group) for _, group in sorted(chips.items()))
    if len({len(group) for group in groups}) != 1 or len(groups[0]) < 2:
        raise ValueError(
            "A split over each chip's cores needs >= 2 devices on every chip, "
            f"got {groups}"
        )
    return groups


def pair_table(groups: Groups) -> tuple[tuple[int, int], ...]:
    """(the chip-mate's mesh index, the rank's half) of every mesh index in
    ``groups``, which must all be pairs."""
    table = {}
    for group in groups:
        if len(group) != 2:
            raise ValueError(f"a split over a chip's cores needs chip pairs: {groups}")
        for half, rank in enumerate(group):
            table[rank] = (group[1 - half], half)
    return tuple(table[rank] for rank in range(len(table)))


@cache
def ep_mesh_and_chip_groups():
    """The EP mesh and ``chip_groups`` of its devices."""
    from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

    mesh = build_ep_mesh(axis_name=_AXIS)
    if mesh is None:
        raise RuntimeError("A split over each chip's cores needs an EP mesh")
    devices = list(mesh.devices.flat)
    # TorchTPU bridge devices do not expose coordinates; resolve their ids
    # against the runtime's physical devices, as moe_preprocessing does.
    if not hasattr(devices[0], "coords"):
        from torch_tpu._internal.distributed import tpu_distributed

        physical = {d.id: d for d in tpu_distributed.global_device_attributes()}
        devices = [physical[d.id] for d in devices]
    return mesh, chip_groups(devices)
