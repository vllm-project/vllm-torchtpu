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
"""Decode megakernel: the key's expert layout against the engine's MoE layout.

A key's config record states the layout its routed experts were exported in,
``ep`` expert-parallel groups of ``etp`` tensor-parallel ranks each (``ep``
x ``etp`` = ``ranks``). The program takes the engine's expert weights in
place, so the engine must lay them the same way: ``ep`` 1 is the experts'
TP over the whole group (no ``--enable-expert-parallel``), ``ep`` above 1 is
``--enable-expert-parallel`` with ``TPU_MOE_EP_TP_SIZE`` = ``etp``. The
platform refuses a mismatch from the parallel config before the weights load
(`planned_form`), the cut op again at bind from the layers the engine built
(`built_form`).
"""

from __future__ import annotations

import json
import os
from typing import Any

Form = tuple[int, int]


def key_form(cfg: dict[str, Any], where: str) -> Form:
    """The expert layout (EP groups, TP ranks a group) a key's config states."""
    ep, etp = cfg.get("ep"), cfg.get("etp")
    if not (isinstance(ep, int) and isinstance(etp, int) and ep >= 1 and etp >= 1):
        raise ValueError(
            f"{where}: the key's config states no expert layout "
            f"(ep {ep!r}, etp {etp!r})"
        )
    ranks = cfg.get("ranks")
    if ranks is not None and ep * etp != int(ranks):
        raise ValueError(
            f"{where}: the key's expert layout EP {ep} x TP {etp} does not "
            f"cover its {ranks} ranks"
        )
    return ep, etp


def config_paths(path: str, rows: list[int]) -> list[str]:
    """The config file of each bucket: `path` with "{rows}" replaced by the
    bucket, or `path` itself for a config of one bucket."""
    if "{rows}" not in path:
        return [path]
    return [path.replace("{rows}", str(int(r))) for r in rows]


def keys_form(paths: list[str]) -> tuple[Form, str] | None:
    """The one expert layout the buckets' configs state, with the config it
    was read from; None when no config file is there to read (the op's own
    refusal names a missing config). Configs that state two layouts are
    refused by name."""
    seen: dict[Form, str] = {}
    for p in paths:
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            seen.setdefault(key_form(json.load(f), p), p)
    if len(seen) > 1:
        raise ValueError(
            "the buckets' configs state different expert layouts: "
            + "; ".join(f"EP {e} x TP {t} ({p})" for (e, t), p in seen.items())
        )
    return next(iter(seen.items()), None)


def planned_form(parallel_config: Any) -> tuple[Form, str] | None:
    """The MoE layout the engine's parallel config and TPU_MOE_EP_TP_SIZE
    build, with the settings that give it; None under TPU_MOE_HIERARCHICAL_EP,
    whose split follows the chip topology (the bind reads what was built)."""
    from vllm_torchtpu import envs

    world = int(parallel_config.tensor_parallel_size) * int(
        parallel_config.data_parallel_size
    )
    if not parallel_config.enable_expert_parallel:
        return (1, world), "no --enable-expert-parallel"
    if envs.TPU_MOE_HIERARCHICAL_EP:
        return None
    ep_tp = int(envs.TPU_MOE_EP_TP_SIZE)
    how = f"--enable-expert-parallel, TPU_MOE_EP_TP_SIZE={ep_tp}"
    if ep_tp <= 1 or world % ep_tp:
        # (moe_hierarchical: a size of 1 or one the group does not divide
        # stays flat EP)
        return (world, 1), how
    return (world // ep_tp, ep_tp), how


def built_form(backbone: Any) -> Form | None:
    """The MoE layout of the expert layers the engine built (EP groups, TP
    ranks a group); None when the backbone (a module) has no expert layer.
    Layers built in two layouts are refused by name."""
    import torch

    if not isinstance(backbone, torch.nn.Module):
        return None
    seen: set[Form] = set()
    for m in backbone.modules():
        par = getattr(getattr(m, "moe_config", None), "moe_parallel_config", None)
        if par is None:
            continue
        seen.add((int(par.ep_size) if par.use_ep else 1, int(par.tp_size)))
    if len(seen) > 1:
        raise ValueError(
            "the engine's expert layers are built in different MoE layouts: "
            + ", ".join(f"EP {e} x TP {t}" for e, t in sorted(seen))
        )
    return next(iter(seen), None)


def engine_args(form: Form) -> str:
    """The engine settings that build a key's expert layout."""
    ep, etp = form
    if ep == 1:
        return "no --enable-expert-parallel"
    return f"--enable-expert-parallel and TPU_MOE_EP_TP_SIZE={etp}"


def refusal(key: Form, where: str, engine: Form, how: str) -> str | None:
    """Why the engine's MoE layout cannot run the key's program, or None."""
    if key == engine:
        return None
    return (
        f"the key's experts are EP {key[0]} x TP {key[1]} ({where}), the "
        f"engine's MoE is EP {engine[0]} x TP {engine[1]} ({how}); the key "
        f"takes {engine_args(key)}"
    )
