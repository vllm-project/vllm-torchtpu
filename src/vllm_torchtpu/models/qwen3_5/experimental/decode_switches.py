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
default and leaves the table. Some of the ragged exchange's paths are the
exception: its streamed and owner combines also change the order, and the
owner combine the precision, of the additions that sum a token's outputs;
the unquantized layers it takes return partials that can round differently.
A path that needs another path (``Path.needs``) is refused without it; a path
that acts only with a layer's own decision (the owner tail) follows that
decision in ``exchange_keywords``.

The section travels in ``VllmConfig.additional_config``, so every process
that holds the engine's config resolves the same switches. It stays in the
compile-cache key, as every section that is not diagnostics-only does.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from vllm_torchtpu import (  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
    config_section,
    envs,
)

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

# Attributes of a routed-experts layer: a callable returning its runner's
# owner-combine facts, and the owner-combine decision made from them.
OWNER_FACTS_ATTR = "_tpu_owner_combine_facts"
OWNER_COMBINE_ATTR = "_tpu_owner_combine"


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
    TPU generations it names; ``needs`` names a path it cannot run without."""

    name: str
    parent: str
    what: str
    owner: str
    default_when: str
    needs: str = ""


# Each parent switch, and how to read whether it is on.
PARENTS: Mapping[str, Callable[[DecodeFastPaths], bool]] = {
    RAGGED_A2A: lambda _: envs.TPU_MOE_RAGGED_A2A,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
    FAST_PATHS: lambda options: options.enabled,
    VERIFY_BLOCK: lambda _: envs.TPU_BATCHED_RPA_VERIFY_BLOCK is not None,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
}

# What the ragged exchange's paths need timed before they run by default.
_A2A_DEFAULT_WHEN = (
    "a same-rig decode A/B of NVFP4 Qwen3.5 and GLM-5 MoE models under DP + EP "
    "on v7x and v6e shows no step slower with the path on"
)

# What the owner combine's paths need timed: they reach only layers with a
# routed scaling factor of 1 (``owner_combine_layer``).
_OWNER_COMBINE_DEFAULT_WHEN = (
    "a same-rig decode A/B of NVFP4 Qwen3.5 MoE models under DP + EP on v7x "
    "and v6e shows no step slower with the path on"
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
        "its token, which sums them (unused where the owner combine is on)",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_sorted_plan",
        RAGGED_A2A,
        "the expert side orders its routes with one sort over the group's "
        "gathered routing",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_row_gather",
        RAGGED_A2A,
        "a row-DMA kernel copies the routes' token rows out of the receive buffer",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_row_scatter",
        RAGGED_A2A,
        "one kernel writes the send buffer",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_send_rows_minor",
        RAGGED_A2A,
        "the row scatter builds its send index with the send rows on the minor axis",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_row_scatter",
    ),
    Path(
        "a2a_routing_dma",
        RAGGED_A2A,
        "one kernel of remote DMAs all-gathers the packed routing",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_plan_kernel",
        RAGGED_A2A,
        "one kernel computes the capacity exchange's fit check, sizes, offsets, "
        "send index and receive rows",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_unquantized",
        RAGGED_A2A,
        "unquantized layers without expert biases take the exchange",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of bf16 Qwen3.5 MoE models, and of NVFP4 ones "
            "with their bf16 MTP layer, under DP + EP on v7x and v6e shows no "
            "step slower with the path on"
        ),
    ),
    Path(
        "a2a_owner_combine",
        RAGGED_A2A,
        "expert outputs go to their token's owner rank, which sums them over "
        "TP in f32 (the shared expert included)",
        owner="yinlin09",
        default_when=_OWNER_COMBINE_DEFAULT_WHEN,
    ),
    Path(
        "a2a_owner_tail",
        RAGGED_A2A,
        "with a2a_owner_combine, the expert kernel's tail sums the owned "
        "tokens and copies the sums to the engine's TP ranks",
        owner="yinlin09",
        default_when=_OWNER_COMBINE_DEFAULT_WHEN,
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
    (the off list) set. Refuses an unknown name in the off list and a path
    that is on without the path it needs."""
    names = tuple(p.name for p in paths)
    off_names = _off_list(off, paths)
    on = frozenset(
        p.name for p in paths if p.name not in off_names and parents[p.parent]
    )
    for p in paths:
        if p.name in on and p.needs and p.needs not in on:
            raise ValueError(
                f"{p.name} needs {p.needs}: remove {p.needs} from "
                f"additional_config.{SECTION}.off."
            )
    return Switches(names=names, paths=on)


def get(vllm_config: "VllmConfig | None") -> Switches:
    """The switches of ``vllm_config``; None (no config) takes the section's
    defaults. ``config_section.parse`` refuses an unknown key or a value of
    another type, and ``resolve`` an unknown name in the off list or a path
    on without the path it needs, with ValueError."""
    options = (
        DecodeFastPaths()
        if vllm_config is None
        else config_section.get(DecodeFastPaths, SECTION, vllm_config)
    )
    parents = {name: read(options) for name, read in PARENTS.items()}
    return resolve(parents, options.off, PATHS)


# The GDN kernel keyword each GDN path turns on, by the shared feature that
# hands it to the GDN ops: `gdn_kernel_options` to the dense and pooled ops,
# `gdn_pooled_kernel_options` to the pooled op only.
GDN_KEYWORDS: Mapping[str, Mapping[str, str]] = {
    "gdn_kernel_options": {"gdn_window_tile": "window_tile"},
    "gdn_pooled_kernel_options": {
        "gdn_packed": "packed_tokens",
        "gdn_single_launch": "single_launch",
        "gdn_paired_heads": "paired_heads",
    },
}


def gdn_kernel_features(vllm_config: "VllmConfig") -> dict[str, tuple]:
    """The `GDN_KEYWORDS` features of the GDN paths that ``vllm_config`` turns
    on, each the sorted ``(keyword, True)`` pairs of its paths (left out with
    none on). Reads only the section, every GDN path's parent switch."""
    options = config_section.get(DecodeFastPaths, SECTION, vllm_config)
    parents = dict.fromkeys(PARENTS, False) | {FAST_PATHS: options.enabled}
    sw = resolve(parents, options.off, PATHS)
    features: dict[str, tuple] = {}
    for feature, keywords in GDN_KEYWORDS.items():
        on = sorted((kw, True) for path, kw in keywords.items() if sw.path(path))
        if on:
            features[feature] = tuple(on)
    return features


def exchange_keywords(sw: Switches, *, owner_combine: bool) -> dict[str, object]:
    """The ragged exchange's keywords that the switches set, for a layer
    whose owner combine is ``owner_combine`` (see ``owner_combine_layer``)."""
    return dict(
        row_gather=sw.path("a2a_row_gather"),
        row_scatter=sw.path("a2a_row_scatter"),
        streamed_combine=sw.path("a2a_streamed_combine"),
        owner_combine=owner_combine,
        sorted_plan=sw.path("a2a_sorted_plan"),
        owner_tail=owner_combine and sw.path("a2a_owner_tail"),
        routing_dma=sw.path("a2a_routing_dma"),
        send_index_rows_minor=sw.path("a2a_send_rows_minor"),
        plan_kernel=sw.path("a2a_plan_kernel"),
    )


@dataclasses.dataclass(frozen=True)
class OwnerCombineFacts:
    """What the MoE runner knows of a layer that decides its owner combine."""

    sequence_parallel: bool
    pcp_size: int
    skip_final_all_reduce: bool
    has_output_transform: bool
    scaling_factor: float
    zero_expert_router: bool


def owner_combine_layer(sw: Switches, facts: OwnerCombineFacts | None) -> bool:
    """Whether a ragged layer's op returns its tokens summed over TP, shared
    expert included. The one decision of the op and the MoE runner."""
    return bool(
        sw.path("a2a_owner_combine")
        and facts is not None
        and not facts.sequence_parallel
        and facts.pcp_size == 1
        and not facts.skip_final_all_reduce
        and not facts.has_output_transform
        and facts.scaling_factor == 1.0
        and not facts.zero_expert_router
    )


def arm_owner_combine(layer: object, sw: Switches) -> bool:
    """Decide ``layer``'s owner combine from ``sw`` (the switches resolved at
    weight load) and the facts its runner gives now (``OWNER_FACTS_ATTR``),
    and store it for the op and the runner (``OWNER_COMBINE_ATTR``)."""
    facts = getattr(layer, OWNER_FACTS_ATTR, None)
    armed = owner_combine_layer(sw, None if facts is None else facts())
    setattr(layer, OWNER_COMBINE_ATTR, armed)
    return armed
