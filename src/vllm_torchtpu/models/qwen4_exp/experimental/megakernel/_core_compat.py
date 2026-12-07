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

import jax.numpy as jnp

from vllm_torchtpu.megakernel.core import collectives
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.modules.gdn.params import GDNTunables
from vllm_torchtpu.megakernel.core.modules.hc import HCSublayer
from vllm_torchtpu.megakernel.core.modules.moe.params import MoETunables

_EXEC_SPEC_FIELDS = frozenset(f.name for f in dataclasses.fields(ExecSpec))
_TILES_FIELDS = frozenset(f.name for f in dataclasses.fields(Tiles))
_MOE_FIELDS = frozenset(f.name for f in dataclasses.fields(MoETunables))
_GDN_FIELDS = frozenset(f.name for f in dataclasses.fields(GDNTunables))
_HC_HAS_FUSED_UP = "fused_up" in inspect.signature(HCSublayer.__init__).parameters
_HC_HAS_AR0ST = "ar0st" in inspect.signature(HCSublayer.__init__).parameters

EXEC_SPEC_HAS_LIVE_ROWS: bool = "live_rows" in _EXEC_SPEC_FIELDS
HIER_EXACT_WIDTH: int | None = getattr(collectives, "HIER_EXACT_WIDTH", None)
HIER_AR2D: int | None = getattr(collectives, "HIER_AR2D", None)

try:
    from vllm_torchtpu.megakernel.core.live_rows import (
        LIVE_ROWS,
        live_on,
        live_rows_from_qsl,
        req_live,
    )
except ImportError:
    LIVE_ROWS = "live_rows"

    def live_rows_from_qsl(qsl: Any, NS: int, T: int) -> Any:
        q = qsl[: NS + 1]
        if q.shape[0] < NS + 1:
            q = jnp.pad(q, (0, NS + 1 - q.shape[0]))
        live = (q[1:] - q[:-1]) > 0
        return jnp.repeat(live.astype(jnp.int32), T)

    def live_on(ctx: Any) -> bool:
        return bool(getattr(ctx.ex, "live_rows", 0)) and LIVE_ROWS in ctx.extra

    def req_live(ctx: Any, s: Any) -> Any:
        return ctx.extra[LIVE_ROWS][s * ctx.ex.T] != 0


def make_exec_spec(**kwargs: Any) -> ExecSpec:
    """Build `ExecSpec` filtering optional #4030 fields (e.g. `live_rows`)."""
    filtered = {k: v for k, v in kwargs.items() if k in _EXEC_SPEC_FIELDS}
    return ExecSpec(**filtered)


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


def make_hc_sublayer(
    inner: Any,
    *,
    fused_up: bool = False,
    ar0st: bool = False,
    **kwargs: Any,
) -> Any:
    """Construct `HCSublayer`, forwarding optional #4030 kwargs when supported."""
    if _HC_HAS_FUSED_UP:
        kwargs["fused_up"] = fused_up
    if _HC_HAS_AR0ST:
        kwargs["ar0st"] = ar0st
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
