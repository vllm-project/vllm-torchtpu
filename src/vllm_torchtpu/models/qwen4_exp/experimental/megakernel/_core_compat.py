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
"""Compatibility helpers bridging shared `vllm_torchtpu.megakernel.core` APIs.

Allows the Qwen4-exp megakernel glue (#4050) to run cleanly both on the older
shared core snapshot in `hhb/qwen4-exp-pd-base` and with the newer reusable
core extensions in #4030 (`Tiles.{ar2d_any16,xlayer_prefetch,scratch_alias}`,
`HIER_EXACT_WIDTH=5`, `HIER_AR2D=6`, `MoETunables.{dedup_vec,skip_pad,
exact_width,local_wn}`, `GDNTunables.vec_rec`, `HCSublayer(..., fused_up=...)`).
"""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any

from vllm_torchtpu.megakernel.core import collectives
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.modules.gdn.params import GDNTunables
from vllm_torchtpu.megakernel.core.modules.hc import HCSublayer
from vllm_torchtpu.megakernel.core.modules.moe.params import MoETunables

_TILES_FIELDS = frozenset(f.name for f in dataclasses.fields(Tiles))
_MOE_FIELDS = frozenset(f.name for f in dataclasses.fields(MoETunables))
_GDN_FIELDS = frozenset(f.name for f in dataclasses.fields(GDNTunables))
_HC_HAS_FUSED_UP = "fused_up" in inspect.signature(HCSublayer.__init__).parameters

HIER_EXACT_WIDTH: int | None = getattr(collectives, "HIER_EXACT_WIDTH", None)
HIER_AR2D: int | None = getattr(collectives, "HIER_AR2D", None)


def make_tiles(
    *,
    modules: dict[str, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> Tiles:
    """Build `Tiles` filtering optional #4030 fields & module tunables."""
    filtered = {k: v for k, v in kwargs.items() if k in _TILES_FIELDS}
    tiles = Tiles(**filtered)
    if modules:
        clean_mods: dict[str, dict[str, Any]] = {}
        for name, cfg in modules.items():
            if name == "moe":
                c = {k: v for k, v in cfg.items() if k in _MOE_FIELDS}
            elif name == "gdn":
                c = {k: v for k, v in cfg.items() if k in _GDN_FIELDS}
            else:
                c = dict(cfg)
            if c:
                clean_mods[name] = c
        if clean_mods:
            tiles = tiles.with_modules(clean_mods)
    return tiles


def replace_tiles(tiles: Tiles, **kwargs: Any) -> Tiles:
    """`dataclasses.replace(tiles, ...)` ignoring fields absent on base core."""
    filtered = {k: v for k, v in kwargs.items() if k in _TILES_FIELDS}
    return dataclasses.replace(tiles, **filtered) if filtered else tiles


def with_moe_tunables(tiles: Tiles, **kwargs: Any) -> Tiles:
    """Attach MoE tunables supported by the active `MoETunables` dataclass."""
    cfg = {k: v for k, v in kwargs.items() if k in _MOE_FIELDS}
    return tiles.with_modules({"moe": cfg}) if cfg else tiles


def make_hc_sublayer(inner: Any, *, fused_up: bool = False, **kwargs: Any) -> Any:
    """Construct `HCSublayer`, forwarding `fused_up` when #4030 core supports it."""
    if _HC_HAS_FUSED_UP:
        kwargs["fused_up"] = fused_up
    return HCSublayer(inner, **kwargs)


def hc_paired_fp8_up(hc_sublayer: Any, ex: ExecSpec) -> bool:
    """Whether `hc_sublayer` uses paired FP8 up-projections for `ex`."""
    fn = getattr(hc_sublayer, "paired_fp8_up_for", None)
    return bool(fn(ex)) if fn is not None else False


def moe_skip_pad(ex: ExecSpec) -> bool:
    """Whether `MoETunables.skip_pad` is enabled on `ex`."""
    return bool(
        getattr(ex.resolved_tiles.module("moe", MoETunables), "skip_pad", False)
    )
