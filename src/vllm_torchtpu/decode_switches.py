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
"""Which decode paths are on.

A path is a change whose only effect is how fast a decode step runs. Each
belongs to one parent switch, which turns it on; ``TPU_DECODE_FAST_PATHS_OFF``
(a comma list of path names) turns single paths off again. ``PATHS`` is the one
list of names, and ``PARENTS`` reads each parent switch from ``envs``.

Imports only ``envs``, so the resolution runs without a device.
"""

import dataclasses
from collections.abc import Callable, Mapping

from vllm_torchtpu import envs

VERIFY_BLOCK = "TPU_BATCHED_RPA_VERIFY_BLOCK"
FAST_PATHS = "TPU_DECODE_FAST_PATHS"
FAST_PATHS_OFF = "TPU_DECODE_FAST_PATHS_OFF"


@dataclasses.dataclass(frozen=True)
class Path:
    """A path: its name in the off list, the switch that turns it on, and
    what it does."""

    name: str
    parent: str
    what: str


# Each parent switch, and how to read whether it is on.
PARENTS: Mapping[str, Callable[[], bool]] = {
    VERIFY_BLOCK: lambda: envs.TPU_BATCHED_RPA_VERIFY_BLOCK is not None,
    FAST_PATHS: lambda: envs.TPU_DECODE_FAST_PATHS,
}

PATHS: tuple[Path, ...] = (
    Path(
        "draft_one_query",
        VERIFY_BLOCK,
        "draft passes of one query per sequence run the one-query decode kernel",
    ),
    Path(
        "interior_blocks",
        FAST_PATHS,
        "batched RPA decode steps whose lanes all read a full KV block skip the "
        "masks and the new-token stitch",
    ),
    Path(
        "full_block_copies",
        FAST_PATHS,
        "batched RPA decode steps whose lanes all read a full KV block copy its "
        "pages with static offsets and sizes",
    ),
    Path(
        "skip_empty_modes",
        FAST_PATHS,
        "batched RPA skips the schedule and kernel of a decode or mixed pass "
        "without sequences",
    ),
    Path(
        "xla_schedule",
        FAST_PATHS,
        "batched RPA builds its decode schedules with array ops",
    ),
)


@dataclasses.dataclass(frozen=True)
class Switches:
    """The resolved switches: the paths that are on, out of ``names``."""

    names: tuple[str, ...]
    paths: frozenset[str]

    def path(self, name: str) -> bool:
        if name not in self.names:
            raise KeyError(f"unknown path {name!r}; valid paths: {self.names}")
        return name in self.paths


def _off_list(off: str, paths: tuple[Path, ...]) -> frozenset[str]:
    names = {p.name for p in paths}
    listed = [n.strip() for n in off.split(",")]
    listed = [n for n in listed if n]
    unknown = [n for n in listed if n not in names]
    if unknown:
        valid = ", ".join(f"{p.name} ({p.what})" for p in paths)
        raise ValueError(
            f"{FAST_PATHS_OFF} names unknown path(s) {', '.join(unknown)}; "
            f"valid paths: {valid or '(none)'}."
        )
    return frozenset(listed)


def resolve(parents: Mapping[str, bool], off: str, paths: tuple[Path, ...]) -> Switches:
    """The switches that ``parents`` (each parent switch's value) and ``off``
    (the off list) set. Refuses an unknown name in the off list."""
    names = tuple(p.name for p in paths)
    off_names = _off_list(off, paths)
    on = frozenset(
        p.name for p in paths if p.name not in off_names and parents[p.parent]
    )
    return Switches(names=names, paths=on)


def get() -> Switches:
    """The switches of the process environment."""
    parents = {name: read() for name, read in PARENTS.items()}
    return resolve(parents, envs.TPU_DECODE_FAST_PATHS_OFF, PATHS)
