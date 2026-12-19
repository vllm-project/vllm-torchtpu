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
"""Which decode paths are on, from ``additional_config["tpu_decode_fast_paths"]``.

    --additional-config '{"tpu_decode_fast_paths": {"enabled": true}}'

A path is a change whose only effect is how fast a decode step runs. Each
belongs to one parent switch, which turns it on; the section's ``off`` list
(path names) turns single paths off again. ``PATHS`` is the one list of
paths, and ``PARENTS`` reads each parent switch. A path stays off by default
until its owner has timed what its ``default_when`` names; it then runs by
default and leaves the table. The ragged exchange's streamed combine is the
exception: it also changes the order of the additions that sum a token's
outputs.

The section travels in ``VllmConfig.additional_config``, so every process
that holds the engine's config resolves the same switches. It stays in the
compile-cache key, as every section that is not diagnostics-only does.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from vllm_torchtpu import config_section, envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The --additional-config section.
SECTION = "tpu_decode_fast_paths"
# The parent switch of the paths that have no switch of their own.
FAST_PATHS = f"{SECTION}.enabled"
# Parent switches that are environment variables of their own.
VERIFY_BLOCK = "TPU_BATCHED_RPA_VERIFY_BLOCK"
# The parent switch of the ragged all-to-all exchange's paths.
RAGGED_A2A = "TPU_MOE_RAGGED_A2A"


@dataclasses.dataclass(frozen=True)
class DecodeFastPaths:
    """``additional_config["tpu_decode_fast_paths"]``."""

    # Turns on the paths whose parent switch is FAST_PATHS.
    enabled: bool = False
    # Names of PATHS to leave off although their parent switch is on. An
    # unknown name fails startup, listing each valid name and what it does.
    off: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Path:
    """A path: its name in the off list, the switch that turns it on, what it
    does, its owner (a GitHub handle), and what must be timed before it runs
    by default: a decode step with the path on against off, on the models and
    TPU generations it names."""

    name: str
    parent: str
    what: str
    owner: str
    default_when: str


# Each parent switch, and how to read whether it is on.
PARENTS: Mapping[str, Callable[[DecodeFastPaths], bool]] = {
    RAGGED_A2A: lambda _: envs.TPU_MOE_RAGGED_A2A,
    FAST_PATHS: lambda options: options.enabled,
    VERIFY_BLOCK: lambda _: envs.TPU_BATCHED_RPA_VERIFY_BLOCK is not None,
}

# What the ragged exchange's paths need timed before they run by default.
_A2A_DEFAULT_WHEN = (
    "a same-rig decode A/B of NVFP4 Qwen3.5 and GLM-5 MoE models under DP + EP "
    "on v7x and v6e shows no step slower with the path on"
)

PATHS: tuple[Path, ...] = (
    Path(
        "draft_one_query",
        VERIFY_BLOCK,
        "draft passes of one query per sequence run the one-query decode kernel",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with MTP on the batched RPA backend with "
            "TPU_BATCHED_RPA_VERIFY_BLOCK=window on v7x and v6e shows no step slower "
            "with the path on"
        ),
    ),
    Path(
        "interior_blocks",
        FAST_PATHS,
        "batched RPA decode steps whose lanes all read a full KV block skip the "
        "masks and the new-token stitch",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 on the batched RPA backend on v7x "
            "and v6e shows no step slower with the path on"
        ),
    ),
    Path(
        "full_block_copies",
        FAST_PATHS,
        "batched RPA decode steps whose lanes all read a full KV block copy its "
        "pages with static offsets and sizes (HND layout)",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 on the batched RPA backend with HND "
            "pages on v7x and v6e shows no step slower with the path on"
        ),
    ),
    Path(
        "embed_rows",
        FAST_PATHS,
        "each rank sends only the embedding rows it owns to their engines",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with TPU_DP_VOCAB_PARALLEL under "
            "DP x TP on v7x and v6e shows no step slower with the path on"
        ),
    ),
    Path(
        "gdn_window_tile",
        FAST_PATHS,
        "GDN verify windows run one position and one value head at a time",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with MTP on v7x and v6e shows no "
            "step slower with the path on"
        ),
    ),
    Path(
        "gdn_packed",
        FAST_PATHS,
        "pooled GDN verify windows hand qkv, b and a to window_tile as one array",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with MTP and gdn_window_tile on, on "
            "v7x and v6e, shows no step slower with the path on"
        ),
    ),
    Path(
        "gdn_single_launch",
        FAST_PATHS,
        "pooled GDN runs its batched and per-sequence segments in one kernel",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 on the unified pool, with and without "
            "MTP, on v7x and v6e shows no step slower with the path on"
        ),
    ),
    Path(
        "gdn_paired_heads",
        FAST_PATHS,
        "pooled GDN window_tile multiplies two value heads per MXU dot and "
        "selects no whole states",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with MTP and gdn_window_tile or "
            "two-slot checkpoints on, on v7x and v6e, shows no step slower with "
            "the path on"
        ),
    ),
    Path(
        "a2a_streamed_combine",
        RAGGED_A2A,
        "the fused expert kernel sends each output row to the rank that sent "
        "its token, which sums them",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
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


def _off_list(off: Sequence[object], paths: tuple[Path, ...]) -> frozenset[str]:
    names = {p.name for p in paths}
    unknown = [n for n in off if not isinstance(n, str) or n not in names]
    if unknown:
        valid = ", ".join(f"{p.name} ({p.what})" for p in paths)
        raise ValueError(
            f"additional_config.{SECTION}.off names unknown path(s) "
            f"{', '.join(map(repr, unknown))}; valid paths: {valid or '(none)'}."
        )
    return frozenset(n for n in off if isinstance(n, str))


def resolve(
    parents: Mapping[str, bool], off: Sequence[object], paths: tuple[Path, ...]
) -> Switches:
    """The switches that ``parents`` (each parent switch's value) and ``off``
    (the off list) set. Refuses an unknown name in the off list."""
    names = tuple(p.name for p in paths)
    off_names = _off_list(off, paths)
    on = frozenset(
        p.name for p in paths if p.name not in off_names and parents[p.parent]
    )
    return Switches(names=names, paths=on)


def get(vllm_config: "VllmConfig | None") -> Switches:
    """The switches of ``vllm_config``; None (no config) takes the section's
    defaults. ``config_section.parse`` refuses an unknown key or a value of
    another type, and ``resolve`` an unknown name in the off list, with
    ValueError; ``TpuPlatform.check_and_update_config`` calls this, so they
    fail at startup."""
    options = (
        DecodeFastPaths()
        if vllm_config is None
        else config_section.get(DecodeFastPaths, SECTION, vllm_config)
    )
    parents = {name: read(options) for name, read in PARENTS.items()}
    return resolve(parents, options.off, PATHS)


def exchange_keywords(sw: Switches) -> dict[str, object]:
    """The keywords ``ragged_a2a_moe`` takes from the switches."""
    return dict(streamed_combine=sw.path("a2a_streamed_combine"))
