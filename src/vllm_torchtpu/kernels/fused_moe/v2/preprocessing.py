# SPDX-License-Identifier: Apache-2.0
"""Physical rank mapping for the activation gather and the split-SparseCore plan."""


def topology_for_coordinates(
    coordinates: tuple[tuple[int, int, int, int], ...],
) -> tuple[int, int, int] | None:
    """What a rank is xor-ed with to reach its X neighbour, its Y neighbour and
    the chip's other die; None unless eight ranks fill a 2 x 2 x 1 host so."""
    if len(coordinates) != 8 or len(set(coordinates)) != 8:
        return None
    minima = tuple(min(c[a] for c in coordinates) for a in range(3))
    keys = tuple(
        tuple(c[a] - minima[a] for a in range(3)) + (c[3],) for c in coordinates
    )
    if set(keys) != {
        (x, y, 0, d) for x in range(2) for y in range(2) for d in range(2)
    }:
        return None
    masks = []
    for axis in (0, 1, 3):
        peers = set()
        for rank, key in enumerate(keys):
            target = list(key)
            target[axis] ^= 1
            peers.add(rank ^ keys.index(tuple(target)))
        if len(peers) != 1:
            return None
        masks.append(peers.pop())
    return masks[0], masks[1], masks[2]
