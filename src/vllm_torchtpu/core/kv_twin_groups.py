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
"""Skip per-request coordinator work for identical ("twin") KV cache groups.

Enabled via ``additional_config["tpu_kv_twin_groups"] = True`` (default off).
Eligibility: exact ``FullAttentionManager`` or ``SlidingWindowManager``
instances sharing full ``kv_cache_spec``, scalar settings, and ``block_pool``.
Execution reuses the shared four-hook coordinator dispatcher in
``vllm_torchtpu.core.kv_coord_replay`` so Mamba align replay and twin-group
replay compose cleanly in a single plan without mutating ``block_pool``
attributes or shrinking ``single_type_managers``.
See ``docs/developers_guide/kv_twin_groups.md`` for design rationale.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.additional_config_flags import (
    KV_TWIN_GROUPS_KEY,
    additional_config_bool,
)
from vllm_torchtpu.core import kv_coord_replay
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Per-group identity: never part of an allocation decision.
_ID_FIELDS = {"kv_cache_group_id"}


def enabled(vllm_config: VllmConfig | None = None) -> bool:
    return additional_config_bool(vllm_config, KV_TWIN_GROUPS_KEY)


def _default_allowed_manager_types() -> tuple[type, ...]:
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )

    return (FullAttentionManager, SlidingWindowManager)


def _class_key(m: Any, allowed_types: tuple[type, ...]) -> Any:
    if type(m) not in allowed_types:
        return (id(m),)
    spec = m.kv_cache_spec
    fields = getattr(spec, "__dataclass_fields__", {})
    spec_key = (
        tuple((f, repr(getattr(spec, f))) for f in sorted(fields))
        if fields
        else repr(spec)
    )
    attrs = tuple(
        (k, repr(v))
        for k, v in sorted(vars(m).items())
        if (isinstance(v, (bool, int, float, str)) or v is None) and k not in _ID_FIELDS
    )
    return (type(m), type(spec), spec_key, id(m.block_pool), attrs)


def eligible_twin_groups(
    coordinator: Any,
    *,
    allowed_types: tuple[type, ...] | None = None,
) -> list[tuple[int, list[int]]]:
    """Return ``[(leader_idx, [follower_idx, ...]), ...]`` for eligible
    FullAttention / SlidingWindow twin classes in ``coordinator``."""
    managers = list(coordinator.single_type_managers)
    if len(managers) < 2:
        return []
    if allowed_types is None:
        allowed_types = _default_allowed_manager_types()
    classes: dict[Any, list[int]] = {}
    for idx, m in enumerate(managers):
        classes.setdefault(_class_key(m, allowed_types), []).append(idx)
    groups = [(idxs[0], idxs[1:]) for idxs in classes.values() if len(idxs) > 1]
    groups.sort(key=lambda g: g[0])
    return groups


def install(
    coordinator: Any,
    *,
    allowed_types: tuple[type, ...] | None = None,
) -> kv_coord_replay._Plan | None:
    """Install twin-group replay on ``coordinator`` via ``kv_coord_replay``."""
    managers = list(coordinator.single_type_managers)
    if len(managers) < 2:
        logger.info(
            "KV twin groups: skipped (%d KV cache groups; no twins)",
            len(managers),
        )
        return None
    groups = eligible_twin_groups(coordinator, allowed_types=allowed_types)
    if not groups:
        logger.info(
            "KV twin groups: skipped (%d groups; no twins)",
            len(managers),
        )
        return None
    plan = kv_coord_replay.install_for_coordinator(coordinator, groups)
    if plan is None:
        logger.info(
            "KV twin groups: skipped (unsupported coordinator %s)",
            type(coordinator).__name__,
        )
        return None
    logger.info(
        "KV twin groups: on (%s=true): %d twin group set(s) of sizes %s",
        KV_TWIN_GROUPS_KEY,
        len(groups),
        [1 + len(fs) for _, fs in groups],
    )
    coordinator._tpu_twins = plan
    return plan


def patch_scheduler_for_twins() -> None:
    """Wrap ``Scheduler.__init__`` once; install twin groups per engine when
    ``additional_config['tpu_kv_twin_groups']`` is true.

    Runs after ``orig_init`` (so connector pool bindings such as
    ``bind_gpu_block_pool`` execute first) and gates installation per engine
    instance so mixed disabled/enabled engines in the same process or across
    forks stay isolated.
    """
    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.__dict__.get("_tpu_twin_patch", False):
        return
    orig_init = Scheduler.__init__

    @functools.wraps(orig_init)
    def __init__(self, vllm_config, *args, **kwargs):
        orig_init(self, vllm_config, *args, **kwargs)
        if enabled(vllm_config):
            install(self.kv_cache_manager.coordinator)

    Scheduler.__init__ = __init__  # type: ignore[method-assign]
    Scheduler._tpu_twin_patch = True
