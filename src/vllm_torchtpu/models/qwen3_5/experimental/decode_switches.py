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
"""Which decode paths are on, from two ``additional_config`` sections:

    --additional-config '{"tpu_decode_fast_paths": {"enabled": true},
                          "tpu_moe_exchange": {"skip_padded_tokens": true}}'

A path is a change whose only effect is how fast a decode step runs. Each
belongs to one parent switch, which turns it on; the ``off`` list of
``tpu_decode_fast_paths`` (path names) turns single paths off again.
``PATHS`` is the one list of paths, and ``PARENTS`` reads each parent
switch: ``tpu_decode_fast_paths.enabled``, and the ``tpu_moe_exchange``
section (`MoeExchange`), which arms the ragged all-to-all exchange, turns on
its paths and holds its typed settings. A path stays off by default until
its owner has timed what its ``default_when`` names; it then runs by default
and leaves the table. Some paths are the exception: the ragged exchange's
streamed and owner combines also change the order, and the owner combine
the precision, of the additions that sum a token's outputs; its fp8
dispatch, SC dispatch and fp8 combine round the rows they send to fp8; the
unquantized layers it takes return partials that can round differently; and
the softmax router top-k can pick other experts where f32 rounding makes
softmax scores tie. A path that needs another path (``Path.needs``) is
refused without it; a path that acts only with a layer's own decision (the
owner tail) follows that decision in ``exchange_keywords``.

Nothing here reads the process environment: both sections travel in
``VllmConfig.additional_config``, which every engine and worker holds (Ray DP
engine actors included), so every process resolves the same switches from
the same config. A launcher that starts ranks on its own must pass each the
same config. Both sections stay in the compile-cache key, as every section
that is not diagnostics-only does.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from vllm_torchtpu import config_section
from vllm_torchtpu.additional_config_sections import (
    TPU_DECODE_FAST_PATHS_KEY as SECTION,
)
from vllm_torchtpu.additional_config_sections import (
    TPU_MOE_EXCHANGE_KEY as EXCHANGE,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# SECTION is the --additional-config section, and EXCHANGE the section of the
# ragged all-to-all exchange (`MoeExchange`), the parent switch of its paths:
# they are on while it is given. Both keys are defined in the registry.
# The parent switch of the paths that have no switch of their own.
FAST_PATHS = f"{SECTION}.enabled"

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


# TPU_MOE_OWNER_OUTPUT_MODE's values.
_OWNER_OUTPUT_MODES = ("off", "on")


@dataclasses.dataclass(frozen=True)
class MoeExchange:
    """``additional_config["tpu_moe_exchange"]``: given, it arms the ragged
    all-to-all exchange where the decode profile names its module
    (``moe_exchange_module``) and turns on the exchange's paths. The fields
    after ``route_capacity`` stand in for main's MoE environment variables
    named in their comments, with their defaults, on the exchange's layers
    only; main's MoE paths keep reading the variables."""

    # Required: True leaves padded tokens unrouted (the runner keeps the mask
    # of padded token rows for it), False exchanges and routes them.
    skip_padded_tokens: bool = False
    # Capacity factors of the token rows each rank sends and receives, and of
    # the routes its experts see, over their uniform-routing mean
    # (`ops/ragged_a2a_adapter.capacity_factors`). Negative: the defaults for
    # the layer's experts per rank and placement. 0.0: the full-size exchange
    # (rows), the rows' factor (routes).
    capacity: float = -1.0
    route_capacity: float = -1.0
    # USE_MOE_SPARSE_CORE.
    use_sparse_core: bool = True
    # ONEHOT_MOE_PERMUTE_THRESHOLD (negative: auto, raised to a full decode
    # step's routed rows, `ops/exchange_gmm.resolve_onehot_permute_threshold`).
    onehot_permute_threshold: int = -1
    # TPU_MOE_OWNER_OUTPUT_MODE, "off" or "on".
    owner_output_mode: str = "off"
    # TPU_MOE_DENSE_EXPERT_THRESHOLD, at least 0.
    dense_expert_threshold: int = 0


def exchange_options(vllm_config: "VllmConfig | None") -> MoeExchange | None:
    """The ``tpu_moe_exchange`` section of ``vllm_config``; None where it is
    not given (or without a config). Raises ValueError for an unknown key or
    a value of another type (``config_section.parse``: a capacity is written
    as a float), a section without ``skip_padded_tokens``, a capacity that is
    not finite, an owner output mode other than "off" and "on", and a
    negative dense expert threshold."""
    if vllm_config is None:
        return None
    additional = vllm_config.additional_config
    raw = additional.get(EXCHANGE) if isinstance(additional, dict) else None
    if raw is None:
        return None
    options = config_section.parse(MoeExchange, EXCHANGE, raw)
    if "skip_padded_tokens" not in raw:
        raise ValueError(
            f"additional_config.{EXCHANGE} needs skip_padded_tokens: true keeps "
            "padded tokens out of the exchange and the routing, false exchanges "
            "and routes them."
        )
    for name in ("capacity", "route_capacity"):
        if not math.isfinite(getattr(options, name)):
            raise ValueError(
                f"additional_config.{EXCHANGE}.{name} must be finite, got "
                f"{getattr(options, name)!r}"
            )
    if options.owner_output_mode not in _OWNER_OUTPUT_MODES:
        raise ValueError(
            f"additional_config.{EXCHANGE}.owner_output_mode must be one of "
            f"{_OWNER_OUTPUT_MODES}, got {options.owner_output_mode!r}"
        )
    if options.dense_expert_threshold < 0:
        raise ValueError(
            f"additional_config.{EXCHANGE}.dense_expert_threshold must be at "
            f"least 0, got {options.dense_expert_threshold}"
        )
    return options


def _fast_paths(vllm_config: "VllmConfig | None") -> DecodeFastPaths:
    """The ``tpu_decode_fast_paths`` section; its defaults without a config."""
    if vllm_config is None:
        return DecodeFastPaths()
    return config_section.get(DecodeFastPaths, SECTION, vllm_config)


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


# Each parent switch, and how to read whether it is on from the engine's
# config (None: the sections' defaults).
PARENTS: Mapping[str, Callable[["VllmConfig | None"], bool]] = {
    EXCHANGE: lambda vllm_config: exchange_options(vllm_config) is not None,
    FAST_PATHS: lambda vllm_config: _fast_paths(vllm_config).enabled,
}

# What the ragged exchange's paths need timed before they run by default.
_A2A_DEFAULT_WHEN = (
    "a same-rig decode A/B of NVFP4 Qwen3.5 and GLM-5 MoE models under DP + EP "
    "on v7x and v6e shows no step slower with the path on"
)

# What the exchange's fp8 paths need besides: they round the rows they send.
_A2A_FP8_DEFAULT_WHEN = (
    "an eval of NVFP4 Qwen3.5 under DP + EP shows the model output unchanged "
    "and " + _A2A_DEFAULT_WHEN
)

# What the owner combine's paths need timed: they reach only layers with a
# routed scaling factor of 1 (``owner_combine_layer``).
_OWNER_COMBINE_DEFAULT_WHEN = (
    "a same-rig decode A/B of NVFP4 Qwen3.5 MoE models under DP + EP on v7x "
    "and v6e shows no step slower with the path on"
)

PATHS: tuple[Path, ...] = (
    Path(
        "verify_window",
        FAST_PATHS,
        "batched RPA verify windows compute the whole window per KV block in one "
        "pass instead of query chunks, at the same KV block (bit-identical "
        "outputs)",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with MTP on the batched RPA backend on "
            "v7x and v6e shows no step slower with the path on"
        ),
    ),
    Path(
        "draft_one_query",
        FAST_PATHS,
        "draft passes of one query per sequence run the one-query decode kernel "
        "at the verify window's KV block",
        owner="yinlin09",
        default_when=(
            "a same-rig decode A/B of Qwen3.5 with MTP on the batched RPA backend with "
            "verify_window on, on v7x and v6e, shows no step slower with the path on"
        ),
        needs="verify_window",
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
        "router_softmax_topk",
        FAST_PATHS,
        "MoE routers that score by softmax with renormalization and no "
        "correction bias select their experts on the logits in one kernel "
        "(the same experts except where f32 rounding makes softmax scores tie)",
        owner="yinlin09",
        default_when=(
            "an eval of Qwen3.8-2.4T shows the model output unchanged and a "
            "same-rig decode A/B of a second softmax-scored MoE model on v7x and "
            "v6e shows no step slower with the path on"
        ),
    ),
    Path(
        "a2a_streamed_combine",
        EXCHANGE,
        "the fused expert kernel sends each output row to the rank that sent "
        "its token, which sums them (unused where the owner combine is on)",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_sorted_plan",
        EXCHANGE,
        "the expert side orders its routes with one sort over the group's "
        "gathered routing",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_row_gather",
        EXCHANGE,
        "a row-DMA kernel copies the routes' token rows out of the receive buffer",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_row_scatter",
        EXCHANGE,
        "one kernel writes the send buffer",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_send_rows_minor",
        EXCHANGE,
        "the row scatter builds its send index with the send rows on the minor axis",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_row_scatter",
    ),
    Path(
        "a2a_routing_dma",
        EXCHANGE,
        "one kernel of remote DMAs all-gathers the packed routing",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_plan_kernel",
        EXCHANGE,
        "one kernel computes the capacity exchange's fit check, sizes, offsets, "
        "send index and receive rows",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
        needs="a2a_sorted_plan",
    ),
    Path(
        "a2a_unquantized",
        EXCHANGE,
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
        EXCHANGE,
        "expert outputs go to their token's owner rank, which sums them over "
        "TP in f32 (the shared expert included)",
        owner="yinlin09",
        default_when=_OWNER_COMBINE_DEFAULT_WHEN,
    ),
    Path(
        "a2a_owner_tail",
        EXCHANGE,
        "with a2a_owner_combine, the expert kernel's tail sums the owned "
        "tokens and copies the sums to the engine's TP ranks",
        owner="yinlin09",
        default_when=_OWNER_COMBINE_DEFAULT_WHEN,
    ),
    Path(
        "a2a_fp8_dispatch",
        EXCHANGE,
        "where the SC dispatch is not taken, the capacity exchange with the plan "
        "kernel and both row copies sends fp8 rows with one float32 scale per "
        "token",
        owner="yinlin09",
        default_when=_A2A_FP8_DEFAULT_WHEN,
    ),
    Path(
        "a2a_route_plan",
        EXCHANGE,
        "where the plan kernel plans the capacity exchange, one counting-sort "
        "kernel orders the local routes instead of XLA's sort and scatters",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_sc_dispatch",
        EXCHANGE,
        "with the owner combine, sorted plan, plan kernel and both row copies, "
        "a SparseCore kernel sends each route's fp8 row into the receiver's "
        "buffer, planned from the sender's own routing, sized for the whole DP "
        "group (needs libtpu's --xla_mosaic_unsafe_allow_multicore_remote_dma)",
        owner="yinlin09",
        default_when=_A2A_FP8_DEFAULT_WHEN,
    ),
    Path(
        "a2a_fp8_combine",
        EXCHANGE,
        "with the SC dispatch and the owner tail, expert output rows travel to "
        "their owner as fp8 with one float32 scale each",
        owner="yinlin09",
        default_when=_A2A_FP8_DEFAULT_WHEN,
    ),
    Path(
        "a2a_fused_expert_mlp",
        EXCHANGE,
        "the local MoE runs a step's gate/up and down grouped matmuls as one "
        "kernel (gmm_v2_mlp) up to 4,096 routed rows, with the same output bits",
        owner="yinlin09",
        default_when=_A2A_DEFAULT_WHEN,
    ),
    Path(
        "a2a_weight_lookahead",
        EXCHANGE,
        "the local MoE's grouped matmuls keep two expert-weight buffers with "
        "lookahead instead of three (same results)",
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
    """The switches of ``vllm_config``; None (no config) takes the sections'
    defaults. ``config_section.parse`` refuses an unknown key or a value of
    another type, ``exchange_options`` a malformed exchange section, and
    ``resolve`` an unknown name in the off list or a path on without the path
    it needs, with ValueError."""
    parents = {name: read(vllm_config) for name, read in PARENTS.items()}
    return resolve(parents, _fast_paths(vllm_config).off, PATHS)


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
    options = _fast_paths(vllm_config)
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
        fp8_dispatch=sw.path("a2a_fp8_dispatch"),
        route_plan_kernel=sw.path("a2a_route_plan"),
        sc_dispatch=sw.path("a2a_sc_dispatch"),
        fp8_combine=sw.path("a2a_fp8_combine"),
        fused_expert_mlp=sw.path("a2a_fused_expert_mlp"),
        weight_lookahead=sw.path("a2a_weight_lookahead"),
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
