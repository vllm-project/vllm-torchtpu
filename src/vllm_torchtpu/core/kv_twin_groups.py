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
Invariants: only contiguous runs of exact ``FullAttentionManager`` or
``SlidingWindowManager`` instances sharing full ``kv_cache_spec``, scalar
settings, and ``block_pool`` are twinned; every distinct pool is monitored for
mutations; frees, hit lookups, and prefix-hit allocation queries run untouched.
See ``docs/developers_guide/kv_twin_groups.md`` for design rationale.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.additional_config_flags import (
    KV_TWIN_GROUPS_KEY,
    additional_config_bool,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_POOL_MUTATORS = (
    "get_new_blocks",
    "free_blocks",
    "cache_full_blocks",
    "touch",
    "evict_blocks",
)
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


_DICT_MUTATORS = (
    "__setitem__",
    "__delitem__",
    "pop",
    "popitem",
    "setdefault",
    "update",
    "clear",
    "__missing__",
)
_SET_MUTATORS = (
    "add",
    "discard",
    "remove",
    "pop",
    "clear",
    "update",
    "difference_update",
    "intersection_update",
    "symmetric_difference_update",
    "__ior__",
    "__iand__",
    "__isub__",
    "__ixor__",
)
_COUNTING: dict[type, type] = {}


def _counting_type(base: type) -> type:
    """A subclass of a dict/set type whose mutators bump the owning class's
    version (``self._tpu_twin_bump``)."""
    cls = _COUNTING.get(base)
    if cls is None:
        names = _DICT_MUTATORS if issubclass(base, dict) else _SET_MUTATORS
        ns: dict[str, Any] = (
            {"__slots__": ("_tpu_twin_bump",)} if not hasattr(base, "__dict__") else {}
        )

        def make(name, f):
            # Bump only when the container really changes, so idempotent writes
            # (a pop of an absent key, a set of the same value, an add of a
            # present member) do not force the twins to run.
            if name == "__setitem__":

                def w(self, key, value):
                    if key not in self or dict.__getitem__(self, key) is not value:
                        self._tpu_twin_bump()
                    return f(self, key, value)
            elif name == "pop" and issubclass(base, dict):

                def w(self, key, *default):
                    if key in self:
                        self._tpu_twin_bump()
                    return f(self, key, *default)
            elif name == "setdefault":

                def w(self, key, *default):
                    if key not in self:
                        self._tpu_twin_bump()
                    return f(self, key, *default)
            elif name == "add":

                def w(self, item):
                    if item not in self:
                        self._tpu_twin_bump()
                    return f(self, item)
            elif name == "discard":

                def w(self, item):
                    if item in self:
                        self._tpu_twin_bump()
                    return f(self, item)
            elif name in ("clear", "popitem"):

                def w(self, *a, **k):
                    if len(self):
                        self._tpu_twin_bump()
                    return f(self, *a, **k)
            else:

                def w(self, *a, **k):
                    self._tpu_twin_bump()
                    return f(self, *a, **k)

            return w

        for name in names:
            if hasattr(base, name):
                ns[name] = make(name, getattr(base, name))
        cls = type("TwinCounting" + base.__name__, (base,), ns)
        _COUNTING[base] = cls
    return cls


class _Class:
    """One class of twin managers. The representative's per-request dicts and
    sets are swapped for counting copies, so any write to them bumps
    ``version``; lists are compared by length; the request's own block list by
    length and tail."""

    def __init__(self, members: list[Any]):
        from collections import defaultdict

        self.rep = members[0]
        self.twins = members[1:]
        self.version = 0
        self.lists: list[str] = []
        if not self.twins:
            return
        for k, v in list(vars(self.rep).items()):
            if k == "req_to_blocks":
                continue
            if isinstance(v, (dict, set)) and not isinstance(v, frozenset):
                cls = _counting_type(type(v))
                new = (
                    cls(v.default_factory, v) if isinstance(v, defaultdict) else cls(v)
                )
                new._tpu_twin_bump = self._bump
                setattr(self.rep, k, new)
            elif isinstance(v, list):
                self.lists.append(k)

    def _bump(self):
        self.version += 1


def _group_managers(
    managers: list[Any],
    allowed_types: tuple[type, ...],
) -> list[list[Any]]:
    """Build ordered manager classes and verify each class is contiguous."""
    classes: dict[Any, list[Any]] = {}
    for m in managers:
        classes.setdefault(_class_key(m, allowed_types), []).append(m)
    grouped = list(classes.values())
    for ms in grouped:
        idx = [managers.index(m) for m in ms]
        if idx != list(range(idx[0], idx[0] + len(idx))):
            raise ValueError(
                "KV twin groups: a class is not a contiguous run of groups; refusing"
            )
    grouped.sort(key=lambda ms: managers.index(ms[0]))
    return grouped


class TwinCoordinator:
    """Replaces four loops of one coordinator instance (attributes only)."""

    def __init__(
        self,
        coord: Any,
        grouped: list[list[Any]],
    ):
        self.coord = coord
        self.all = list(coord.single_type_managers)
        self.index = {id(m): i for i, m in enumerate(self.all)}
        self.mutations = 0
        self.pools: list[Any] = []
        seen_pools: set[int] = set()
        for m in self.all:
            pool = m.block_pool
            if id(pool) in seen_pools:
                continue
            seen_pools.add(id(pool))
            self.pools.append(pool)
            self._wrap_pool(pool)
        self.classes = [_Class(ms) for ms in grouped]
        self.reps = [c.rep for c in self.classes]
        self.orig = {}
        for name in (
            "remove_skipped_blocks",
            "get_num_blocks_to_allocate",
            "allocate_new_blocks",
            "cache_blocks",
        ):
            self.orig[name] = getattr(coord, name)
            setattr(coord, name, getattr(self, name))
        self.skipped = 0
        self.ran = 0

    def _wrap_pool(self, pool: Any) -> None:
        for name in _POOL_MUTATORS:
            setattr(pool, name, self._count(getattr(pool, name)))
        self._count_hash_map(pool)
        reset = pool.reset_prefix_cache

        @functools.wraps(reset)
        def reset_and_rewrap(*a, **k):
            self.mutations += 1
            r = reset(*a, **k)
            self._count_hash_map(pool)
            return r

        pool.reset_prefix_cache = reset_and_rewrap

    def _count(self, fn):
        @functools.wraps(fn)
        def w(*a, **k):
            self.mutations += 1
            return fn(*a, **k)

        return w

    def _count_hash_map(self, pool: Any) -> None:
        hmap = pool.cached_block_hash_to_block
        if getattr(hmap, "_tpu_twin_counted", False):
            return
        for name in ("insert", "pop"):
            setattr(hmap, name, self._count(getattr(hmap, name)))
        hmap._tpu_twin_counted = True

    def _sig(self, c: _Class, rid: str):
        m = c.rep
        blocks = m.req_to_blocks.get(rid)
        if blocks:
            n = len(blocks)
            head = (n, id(blocks[-1]), id(blocks[-2]) if n > 1 else 0)
        else:
            head = -1 if blocks is None else 0
        return (
            head,
            c.version,
            self.mutations,
            [len(getattr(m, k)) for k in c.lists],
        )

    def _call(self, name: str, managers: list, args: tuple, kwargs: dict):
        coord = self.coord
        coord.single_type_managers = managers
        try:
            return self.orig[name](*args, **kwargs)
        finally:
            coord.single_type_managers = self.all

    def _run(self, name: str, rid: str, args: tuple, kwargs: dict):
        """Class by class in group order: run the representative alone, then,
        only if it changed something for this request, its twins."""
        out = []
        for c in self.classes:
            if not c.twins:
                r = self._call(name, [c.rep], args, kwargs)
                out.append(
                    (c, r[0] if name == "allocate_new_blocks" else r, False, None)
                )
                continue
            before = self._sig(c, rid)
            r = self._call(name, [c.rep], args, kwargs)
            rep_res = r[0] if name == "allocate_new_blocks" else r
            changed = self._sig(c, rid) != before or (
                name == "allocate_new_blocks" and len(rep_res) > 0
            )
            if changed:
                tr = self._call(name, c.twins, args, kwargs)
                self.ran += len(c.twins)
                out.append((c, rep_res, True, tr))
            else:
                self.skipped += len(c.twins)
                out.append((c, rep_res, False, None))
        return out

    # --- the four loops ---------------------------------------------------
    def remove_skipped_blocks(self, request_id, *args, **kwargs):
        self._run("remove_skipped_blocks", request_id, (request_id,) + args, kwargs)

    def cache_blocks(self, request, num_computed_tokens, *args, **kwargs):
        self._run(
            "cache_blocks",
            request.request_id,
            (request, num_computed_tokens) + args,
            kwargs,
        )

    def get_num_blocks_to_allocate(
        self, request_id, num_tokens, new_computed_blocks, *args, **kwargs
    ):
        if any(len(g) for g in new_computed_blocks):  # prefix hit: original loop
            return self.orig["get_num_blocks_to_allocate"](
                request_id, num_tokens, new_computed_blocks, *args, **kwargs
            )
        total = 0
        for c, rep_n, ran, twin_n in self._run(
            "get_num_blocks_to_allocate",
            request_id,
            (request_id, num_tokens, new_computed_blocks) + args,
            kwargs,
        ):
            total += rep_n + (twin_n if ran else rep_n * len(c.twins))
        return total

    def allocate_new_blocks(self, request_id, *args, **kwargs):
        out: list[Any] = [[] for _ in self.all]
        for c, rep_res, ran, twin_res in self._run(
            "allocate_new_blocks", request_id, (request_id,) + args, kwargs
        ):
            out[self.index[id(c.rep)]] = rep_res
            if ran and twin_res is not None:
                for m, r in zip(c.twins, twin_res):
                    out[self.index[id(m)]] = r
        return tuple(out)


def install(
    coordinator: Any,
    *,
    allowed_types: tuple[type, ...] | None = None,
) -> TwinCoordinator | None:
    """Install ``TwinCoordinator`` when at least one class has twin groups."""
    managers = list(coordinator.single_type_managers)
    if len(managers) < 2:
        logger.info(
            "KV twin groups: skipped (%d KV cache groups; no twins)",
            len(managers),
        )
        return None
    if allowed_types is None:
        allowed_types = _default_allowed_manager_types()
    grouped = _group_managers(managers, allowed_types)
    if not any(len(ms) > 1 for ms in grouped):
        logger.info(
            "KV twin groups: skipped (%d groups in %d classes; no twins)",
            len(managers),
            len(grouped),
        )
        return None
    tc = TwinCoordinator(coordinator, grouped)
    logger.info(
        "KV twin groups: on (%s=true): %d groups in %d classes across %d pool(s)",
        KV_TWIN_GROUPS_KEY,
        len(tc.all),
        len(tc.classes),
        len(tc.pools),
    )
    coordinator._tpu_twins = tc
    return tc


def patch_kv_cache_manager_for_twins(
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Wrap ``KVCacheManager`` coordinators when ``tpu_kv_twin_groups`` is set."""
    if not enabled(vllm_config):
        return None
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(KVCacheManager, "_tpu_twin_patch", False):
        return True
    orig_init = KVCacheManager.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        install(self.coordinator)

    KVCacheManager.__init__ = __init__  # type: ignore[method-assign]
    KVCacheManager._tpu_twin_patch = True
    return True
