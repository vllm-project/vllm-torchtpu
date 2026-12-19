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
Some of the ragged exchange's paths are the exception: its streamed and owner
combines also change the order, and the owner combine the precision, of the
additions that sum a token's outputs; the unquantized layers it takes return
partials that can round differently.
A path that needs another path (``Path.needs``) is refused without it; a path
that acts only with a layer's own decision (the owner tail) follows that
decision in ``exchange_keywords``.

Imports only ``envs``, so the resolution runs without a device.
"""

import dataclasses
from collections.abc import Callable, Mapping

from vllm_torchtpu import envs

RAGGED_A2A = "TPU_MOE_RAGGED_A2A"
VERIFY_BLOCK = "TPU_BATCHED_RPA_VERIFY_BLOCK"
FAST_PATHS = "TPU_DECODE_FAST_PATHS"
FAST_PATHS_OFF = "TPU_DECODE_FAST_PATHS_OFF"

# Attributes of a routed-experts layer: a callable returning its runner's
# owner-combine facts, and the owner-combine decision made from them.
OWNER_FACTS_ATTR = "_tpu_owner_combine_facts"
OWNER_COMBINE_ATTR = "_tpu_owner_combine"


@dataclasses.dataclass(frozen=True)
class Path:
    """A path: its name in the off list, the switch that turns it on, and
    what it does; ``needs`` names a path it cannot run without."""

    name: str
    parent: str
    what: str
    needs: str = ""


# Each parent switch, and how to read whether it is on.
PARENTS: Mapping[str, Callable[[], bool]] = {
    RAGGED_A2A: lambda: envs.TPU_MOE_RAGGED_A2A,
    VERIFY_BLOCK: lambda: envs.TPU_BATCHED_RPA_VERIFY_BLOCK is not None,
    FAST_PATHS: lambda: envs.TPU_DECODE_FAST_PATHS,
}

PATHS: tuple[Path, ...] = (
    Path(
        "a2a_streamed_combine",
        RAGGED_A2A,
        "the fused expert kernel sends each output row to the rank that sent "
        "its token, which sums them (unused where the owner combine is on)",
    ),
    Path(
        "a2a_sorted_plan",
        RAGGED_A2A,
        "the expert side orders its routes with one sort over the group's "
        "gathered routing",
    ),
    Path(
        "a2a_row_gather",
        RAGGED_A2A,
        "a row-DMA kernel copies the routes' token rows out of the receive buffer",
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_row_scatter",
        RAGGED_A2A,
        "one kernel writes the send buffer",
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_send_rows_minor",
        RAGGED_A2A,
        "the row scatter builds its send index with the send rows on the minor axis",
        needs="a2a_row_scatter",
    ),
    Path(
        "a2a_routing_dma",
        RAGGED_A2A,
        "one kernel of remote DMAs all-gathers the packed routing",
    ),
    Path(
        "a2a_plan_kernel",
        RAGGED_A2A,
        "one kernel computes the capacity exchange's fit check, sizes, offsets, "
        "send index and receive rows",
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_unquantized",
        RAGGED_A2A,
        "unquantized layers without expert biases take the exchange",
    ),
    Path(
        "a2a_owner_combine",
        RAGGED_A2A,
        "expert outputs go to their token's owner rank, which sums them over "
        "TP in f32 (the shared expert included)",
    ),
    Path(
        "a2a_owner_tail",
        RAGGED_A2A,
        "with a2a_owner_combine, the expert kernel's tail sums the owned "
        "tokens and copies the sums to the engine's TP ranks",
    ),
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
        "pages with static offsets and sizes (HND layout)",
    ),
    Path(
        "gdn_window_tile",
        FAST_PATHS,
        "GDN verify windows run one position and one value head at a time",
    ),
    Path(
        "gdn_packed",
        FAST_PATHS,
        "pooled GDN verify windows hand qkv, b and a to window_tile as one array",
    ),
    Path(
        "gdn_single_launch",
        FAST_PATHS,
        "pooled GDN runs its batched and per-sequence segments in one kernel",
    ),
    Path(
        "gdn_paired_heads",
        FAST_PATHS,
        "pooled GDN window_tile multiplies two value heads per MXU dot and "
        "selects no whole states",
    ),
    Path(
        "embed_rows",
        FAST_PATHS,
        "each rank sends only the embedding rows it owns to their engines",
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
                f"{p.name} needs {p.needs}: remove {p.needs} from {FAST_PATHS_OFF}."
            )
    return Switches(names=names, paths=on)


def get() -> Switches:
    """The switches of the process environment."""
    parents = {name: read() for name, read in PARENTS.items()}
    return resolve(parents, envs.TPU_DECODE_FAST_PATHS_OFF, PATHS)


def exchange_keywords(sw: Switches, *, owner_combine: bool) -> dict[str, object]:
    """The keywords ``ragged_a2a_moe`` takes from the switches, for a layer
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


def arm_owner_combine(layer, sw: Switches | None = None) -> bool:
    """Decide ``layer``'s owner combine from the facts its runner gives now
    (``OWNER_FACTS_ATTR``) and store it for the op and the runner
    (``OWNER_COMBINE_ATTR``)."""
    facts = getattr(layer, OWNER_FACTS_ATTR, None)
    armed = owner_combine_layer(
        get() if sw is None else sw, None if facts is None else facts()
    )
    setattr(layer, OWNER_COMBINE_ATTR, armed)
    return armed
