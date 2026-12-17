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
"""Main's test cases for `test_raiden_store_offload.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import contextlib
import enum
import os
import sys
import types
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    make_offload_key,
)


def _key(n: int) -> bytes:
    return b"hash_%04d" % n


def _group_key(n: int, group_idx: int) -> OffloadKey:
    # A key as the offloading scheduler builds it: block hash + KV cache group.
    return make_offload_key(b"hash_%04d" % n, group_idx)


def _ctx(req_id: str = "req") -> ReqContext:
    return ReqContext(req_id=req_id)


class FakeBlockStatus(enum.Enum):
    INIT = 0
    REMOTE = 1
    HOST = 2
    HBM = 3
    HOST_AND_HBM = 4
    SHARED_STORAGE = 5


@dataclass(frozen=True)
class FakeRaidenId:
    """A peer's id. Compares by value, as Raiden's RaidenId does."""

    job_name: str = "peer"
    job_replica_id: str = ""
    data_name: str = ""
    data_replica_idx: int = 0


class FakeRaidenBlockId:
    def __init__(
        self,
        raiden_id=None,
        host_block_id=-1,
        status=FakeBlockStatus.INIT,
        device_block_id=-1,
    ):
        self.raiden_id = raiden_id
        self.host_block_id = host_block_id
        self.device_block_id = device_block_id
        self.status = status


FAKE_STORE_TYPES = SimpleNamespace(
    BlockStatus=FakeBlockStatus, RaidenBlockId=FakeRaidenBlockId
)


@dataclass
class _Entry:
    status: FakeBlockStatus
    device_block_id: int = -1
    pin_count: int = 0
    # Mirrors Raiden's eviction-candidate list: a displaced entry that still
    # physically exists (and holds its host block) but is invisible to
    # lookup. A same-hash insert reclaims it; nothing else brings it back.
    is_candidate: bool = False


@dataclass
class _Call:
    name: str
    args: tuple


class FakeKVCacheStore:
    """In-memory stand-in for tpu_sync's KVCacheStore python wrapper."""

    def __init__(self):
        self.entries: dict[bytes, _Entry] = {}
        self.calls: list[_Call] = []
        self.fail_insert = False
        self.fail_save = False
        self.fail_load = False
        self.fail_read_remote = False
        self.raiden_id = object()
        # Global registry entries: maps sub-hash -> peer REMOTE slice.
        # Queried on local miss when enable_global=True. registry_down simulates
        # graceful degradation during registry outages (falls back to local).
        self.global_entries: dict[bytes, FakeRaidenBlockId] = {}
        self.registry_down = False
        # Set by set_eviction_callback(); fired by simulate_evict().
        self.eviction_callback = None
        # Storage tier behind the host pool: sub-hashes whose files exist.
        # Empty means the store has no storage tier.
        self.storage_entries: set[bytes] = set()
        # With a storage tier, a failed save also drops the entry's pin,
        # which is what makes raiden refuse the caller's retry.
        self.failed_save_drops_pin = False
        # Refuse to launch a read_remote call that includes storage slices;
        # a call with only peer slices is unaffected.
        self.fail_storage_read = False
        # Peers whose read_remote launch is refused.
        self.fail_read_remote_peers: set[object] = set()
        # Queued terminal outcomes drained asynchronously by poll methods.
        self._save_done: list[bytes] = []
        self._save_failed: list[bytes] = []
        self._load_done: list[bytes] = []
        self._load_failed: list[bytes] = []
        self._remote_done: list[bytes] = []
        self._remote_failed: list[bytes] = []
        self._saving: list[bytes] = []
        self._loading: list[bytes] = []
        self._remote_reading: list[bytes] = []
        self._remote_device_ids: dict[bytes, int] = {}
        # The in-flight read_remote hashes whose source is the storage tier.
        self._storage_reading: set[bytes] = set()

    # -- store surface used by the manager -----------------------------

    def lookup(self, block_hashes, enable_global=False, pin_found=True):
        # Mirrors Raiden: every locally cached hit is PINNED as it is found, so
        # the answer cannot be evicted before the caller uses it, unless the
        # caller opts out with pin_found=False. Registry-only hits name a
        # peer's block and are never pinned. Candidates are peeked, never
        # pinned, so a lookup cannot resurrect one.
        self.calls.append(
            _Call("lookup", (list(block_hashes), enable_global, pin_found))
        )
        block_hashes = list(block_hashes)
        out = []
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.is_candidate:
                # Candidates are invisible to lookup (Peek semantics).
                entry = None
            if entry is None:
                if enable_global and not self.registry_down:
                    remote = self.global_entries.get(h)
                    if remote is not None:
                        out.append((h, remote))
                        continue
                break
            if pin_found:
                entry.pin_count += 1
            out.append(
                (
                    h,
                    SimpleNamespace(
                        status=entry.status,
                        device_block_id=entry.device_block_id,
                        host_block_id=-1,
                    ),
                )
            )
        # Past the first hash the host pool (and registry) cannot answer, the
        # storage tier answers for the rest, again up to its own first miss.
        # It is asked whether or not enable_global is set, and its
        # SHARED_STORAGE hits are never pinned.
        for h in block_hashes[len(out) :]:
            if h not in self.storage_entries:
                break
            out.append(
                (
                    h,
                    SimpleNamespace(
                        status=FakeBlockStatus.SHARED_STORAGE,
                        device_block_id=-1,
                        host_block_id=-1,
                    ),
                )
            )
        return out

    def release(self, block_hashes) -> None:
        self.calls.append(_Call("release", (list(block_hashes),)))
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.pin_count > 0:
                entry.pin_count -= 1

    def insert(self, block_hashes, slices, on_host) -> bool:
        self.calls.append(_Call("insert", (list(block_hashes), list(slices), on_host)))
        if self.fail_insert:
            return False
        for h, s in zip(block_hashes, slices):
            entry = self.entries.get(h)
            if entry is not None and entry.is_candidate:
                # Mirrors Raiden's ReclaimStaleCandidate: a same-hash
                # re-admission erases the stale candidate (host block
                # returned, registry unregistered) and inserts fresh.
                del self.entries[h]
                entry = None
            if entry is None:
                self.entries[h] = _Entry(
                    status=s.status, device_block_id=s.device_block_id, pin_count=1
                )
            else:
                entry.pin_count += 1
        return True

    def save(self, block_hashes, dst_raiden_id=None) -> bool:
        self.calls.append(_Call("save", (list(block_hashes), dst_raiden_id)))
        if self.fail_save:
            return False
        # Mirror Raiden C++ preconditions: hashes must exist in HBM status
        # and be pinned.
        for h in block_hashes:
            entry = self.entries.get(h)
            if (
                entry is None
                or entry.status != FakeBlockStatus.HBM
                or entry.pin_count <= 0
                or h in self._saving
            ):
                return False
        self._saving.extend(block_hashes)
        return True

    def load(self, block_hashes, device_block_ids, slices=None) -> bool:
        self.calls.append(_Call("load", (list(block_hashes), list(device_block_ids))))
        if self.fail_load:
            return False
        # Mirror Raiden C++ preconditions for a local source: the entry must be
        # resident and pinned, and the successful load spends that pin.
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is None or entry.pin_count <= 0 or h in self._loading:
                return False
        self._loading.extend(block_hashes)
        return True

    def read_remote(self, block_hashes, slices, device_block_ids):
        self.calls.append(
            _Call(
                "read_remote",
                (list(block_hashes), list(slices), list(device_block_ids)),
            )
        )
        if self.fail_read_remote:
            return False
        # Mirror Raiden: a peer or storage read consults nothing locally and
        # needs no pin. It only needs a REMOTE or SHARED_STORAGE slice naming
        # the source, and one destination device block per hash. One call may
        # mix storage slices with REMOTE slices, but the REMOTE ones must all
        # name the same peer (RaidenId compares by value).
        if len(slices) != len(block_hashes) or len(device_block_ids) != len(
            block_hashes
        ):
            return False
        readable = (FakeBlockStatus.REMOTE, FakeBlockStatus.SHARED_STORAGE)
        if any(sl is None or sl.status not in readable for sl in slices):
            return False
        peers = {sl.raiden_id for sl in slices if sl.status == FakeBlockStatus.REMOTE}
        if len(peers) > 1 or peers & self.fail_read_remote_peers:
            return False
        storage = {
            h
            for h, sl in zip(block_hashes, slices)
            if sl.status == FakeBlockStatus.SHARED_STORAGE
        }
        if storage and self.fail_storage_read:
            return False
        for h in block_hashes:
            if h in self._remote_reading:
                return False
        self._remote_reading.extend(block_hashes)
        for h, d in zip(block_hashes, device_block_ids):
            self._remote_device_ids[h] = d
        self._storage_reading.update(storage)
        return True

    def poll_save_status(self):
        # Mirrors Raiden's five-element save poll: (done, failed, pending,
        # existing, unregistered). The last two annotate REMOTE save failures
        # and stay empty here, because this connector only saves locally.
        done, self._save_done = self._save_done, []
        failed, self._save_failed = self._save_failed, []
        return done, failed, list(self._saving), [], []

    def poll_load_status(self):
        done, self._load_done = self._load_done, []
        failed, self._load_failed = self._load_failed, []
        return done, failed, list(self._loading)

    def poll_remote_read_status(self):
        done, self._remote_done = self._remote_done, []
        failed, self._remote_failed = self._remote_failed, []
        return done, failed, list(self._remote_reading)

    # -- test controls --------------------------------------------------

    def complete_save(self, block_hashes, success=True) -> None:
        # A save that lands spends one pin per hash; a failed one spends none,
        # which is what makes the caller's retry legal. Unless the store has
        # a storage tier (failed_save_drops_pin): then raiden drops the pin of
        # a failed save too, and the retry is refused.
        for h in block_hashes:
            self._saving.remove(h)
            if success:
                entry = self.entries[h]
                entry.status = FakeBlockStatus.HOST_AND_HBM
                entry.pin_count -= 1
                self._save_done.append(h)
            else:
                if self.failed_save_drops_pin:
                    self.entries[h].pin_count -= 1
                self._save_failed.append(h)

    def complete_load(self, block_hashes, success=True) -> None:
        # Same contract as a save: only a landed load spends the pin.
        for h in block_hashes:
            self._loading.remove(h)
            if success:
                self.entries[h].pin_count -= 1
                self._load_done.append(h)
            else:
                self._load_failed.append(h)

    def complete_remote_read(self, block_hashes, success=True) -> None:
        # The bytes land in the destination device blocks. A peer read records
        # nothing locally either way. A storage read that lands also publishes
        # the block into the host pool, unpinned and under this store's own
        # id, unless the hash is already there (raiden admits per block and
        # declines duplicates).
        for h in block_hashes:
            self._remote_reading.remove(h)
            from_storage = h in self._storage_reading
            self._storage_reading.discard(h)
            if success and from_storage and h not in self.entries:
                self.entries[h] = _Entry(
                    status=FakeBlockStatus.HOST_AND_HBM,
                    device_block_id=self._remote_device_ids[h],
                )
            (self._remote_done if success else self._remote_failed).append(h)

    def calls_named(self, name: str) -> list[_Call]:
        return [c for c in self.calls if c.name == name]

    def set_eviction_callback(self, callback) -> None:
        self.calls.append(_Call("set_eviction_callback", (callback,)))
        self.eviction_callback = callback

    def simulate_evict(self, block_hashes: list[bytes]) -> None:
        """Fire the registered callback, as the C++ host LRU sweep would."""
        if self.eviction_callback is not None:
            self.eviction_callback(block_hashes)

    def pinned_hashes(self) -> dict[bytes, int]:
        """Sub-hashes the store still holds a pin for, and how many."""
        return {h: e.pin_count for h, e in self.entries.items() if e.pin_count}


def make_manager(
    store, *, device_block_size_factor=4, num_blocks=8, world_size=2, **kwargs
):
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

    return RaidenOffloadingManager(
        kernel_physical_blocks_capacity=num_blocks * device_block_size_factor,
        offload_logical_blocks_capacity=num_blocks,
        device_block_size_factor=device_block_size_factor,
        world_size=world_size,
        raiden_controller_port=0,
        raiden_job_name="test",
        store=store,
        store_types=FAKE_STORE_TYPES,
        **kwargs,
    )


def make_global_manager(store, **kwargs):
    """Manager with the global registry enabled."""
    # Set PYTHONHASHSEED to satisfy registry requirement for cross-replica hash parity.
    with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
        return make_manager(
            store,
            global_registry_address="registry:50051",
            store_server_ip="10.0.0.1",
            **kwargs,
        )


def sub_hashes(
    key: bytes,
    device_block_size_factor: int = 4,
    key_namespace: bytes = b"",
    ns: bytes = b"",
) -> list[bytes]:
    prefix = key_namespace or ns
    return [
        prefix + key + i.to_bytes(4, "big") for i in range(device_block_size_factor)
    ]


def seed_host_entries(store, key: bytes, device_block_size_factor: int = 4) -> None:
    for sub_hash in sub_hashes(key, device_block_size_factor):
        store.entries[sub_hash] = _Entry(status=FakeBlockStatus.HOST)


def displace_entries(store, key: bytes, device_block_size_factor: int = 4) -> None:
    """Move `key`'s entries to the eviction-candidate list: invisible to
    lookup but still physically present (holding their host blocks), exactly
    as a store admission's displacement leaves them until the GC or a
    same-hash re-admission collects them."""
    for sub_hash in sub_hashes(key, device_block_size_factor):
        store.entries[sub_hash].is_candidate = True


def seed_global_entries(
    store,
    key: bytes,
    device_block_size_factor: int = 4,
    key_namespace: bytes = b"",
    ns: bytes = b"",
    raiden_id: object | None = None,
) -> None:
    """Publish a peer's REMOTE slices for `key` in the fake registry: one peer
    owns the whole key, `raiden_id` or else a peer of its own."""
    prefix = key_namespace or ns
    peer = raiden_id if raiden_id is not None else object()
    for i, sub_hash in enumerate(sub_hashes(key, device_block_size_factor, prefix)):
        store.global_entries[sub_hash] = FakeRaidenBlockId(
            raiden_id=peer, host_block_id=100 + i, status=FakeBlockStatus.REMOTE
        )


def seed_storage_entries(store, key: bytes, device_block_size_factor: int = 4) -> None:
    """Put `key`'s sub-hashes in the fake storage tier."""
    store.storage_entries.update(sub_hashes(key, device_block_size_factor))


class _FakeFinishedRequest:
    """Request stand-in for the finished-request store path."""

    def __init__(
        self, req_id, num_tokens, num_computed_tokens, status, num_prompt_tokens=None
    ):
        self.request_id = req_id
        self.num_tokens = num_tokens
        self.num_computed_tokens = num_computed_tokens
        self.num_prompt_tokens = (
            num_tokens if num_prompt_tokens is None else num_prompt_tokens
        )
        self.status = status
        self.kv_transfer_params = None

    def is_finished(self):
        return True

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return None


@contextlib.contextmanager
def _full_attention_backend_patches(backend=None, dense_backend=None):
    """Resolve the TPU full-attention backend without a platform.

    `dense_backend` stands for the runner's plain `Attention` backend
    (`TpuPlatform._find_dense_attention_backend`) in a worker; None is the
    engine core, which selects `backend` as a drafter's K/V layer selects it.
    """
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    with (
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
            "_find_dense_attention_backend",
            return_value=dense_backend,
        ),
        patch(
            "vllm.v1.attention.selector.get_attn_backend",
            return_value=backend or PallasAttentionBackend,
        ) as selector,
        patch(
            "vllm.config.set_current_vllm_config",
            return_value=contextlib.nullcontext(),
        ),
    ):
        yield selector


class TestRaidenStoreWorkerStub(unittest.TestCase):
    def test_spec_warns_when_controller_port_in_ephemeral_range(self):
        from vllm_torchtpu.offload import raiden_store as rs

        with (
            patch.object(rs, "_get_ephemeral_port_range", return_value=(32768, 60999)),
            patch.object(rs.logger, "warning") as warning,
        ):
            default_spec = _build_spec({})
            self.assertEqual(default_spec.raiden_controller_port, 27800)
            warning.assert_not_called()

            ephemeral_spec = _build_spec({"raiden_controller_port": 48800})
            self.assertEqual(ephemeral_spec.raiden_controller_port, 48800)
            warning.assert_called_once()
            rendered = warning.call_args.args[0] % warning.call_args.args[1:]
            self.assertIn("48800", rendered)
            self.assertIn("32768..60999", rendered)
            self.assertIn("raiden_controller_port", rendered)

            warning.reset_mock()
            dp_offset_spec = _build_spec(
                {"raiden_controller_port": 32766}, dp_rank_local=2
            )
            self.assertEqual(dp_offset_spec.raiden_controller_port, 32768)
            warning.assert_called_once()
            dp_rendered = warning.call_args.args[0] % warning.call_args.args[1:]
            self.assertIn("base=32766 + dp_rank_local=2", dp_rendered)


def _isolate_storage_env(test: unittest.TestCase) -> None:
    """Run `test` with no storage-tier variables and a seeded hash."""
    prefixes = ("RAIDEN_STORAGE_", "EXPERIMENTAL_RAIDEN_STORAGE_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env["PYTHONHASHSEED"] = "0"
    patcher = patch.dict(os.environ, env, clear=True)
    patcher.start()
    test.addCleanup(patcher.stop)


def _storage_config(**overrides):
    from vllm_torchtpu.offload.raiden_store import RaidenStorageConfig

    fields = {
        "storage_type": "posix",
        "root_dir": "/mnt/kv",
        "model_name": "org/model",
        "capacity_bytes": 1 << 30,
    }
    fields.update(overrides)
    return RaidenStorageConfig(**fields)


class _FakeParallelismConfig:
    """Stand-in for raiden's ParallelismConfig binding, same defaults."""

    def __init__(self):
        self.tp_size = -1
        self.tp_rank = -1
        self.pcp_size = -1
        self.pcp_rank = -1
        self.pp_size = -1
        self.pp_rank = -1


class _FakeBackendConfig:
    """Stand-in for raiden's BackendConfig binding; records its properties."""

    def __init__(self):
        self.type = ""
        self.parallelism = _FakeParallelismConfig()
        self.properties: dict[str, str] = {}

    def set_property(self, key: str, value: str) -> None:
        # The binding takes strings only.
        assert isinstance(value, str), (key, value)
        self.properties[key] = value


FAKE_STORAGE_IMPL = SimpleNamespace(
    BackendConfig=_FakeBackendConfig, ParallelismConfig=_FakeParallelismConfig
)


def _fake_tpu_sync(impl, kv_cache_manager_cls=None):
    """Patch sys.modules so tpu_sync.api.torch.kv_cache_manager is a stub
    whose _torch_impl() returns `impl`. The packages are real modules linked
    by attribute, so `from tpu_sync.api.torch import kv_cache_manager` finds
    the stub too."""
    kcm = types.ModuleType("tpu_sync.api.torch.kv_cache_manager")
    kcm._torch_impl = lambda: impl
    if kv_cache_manager_cls is not None:
        kcm.KVCacheManager = kv_cache_manager_cls
    modules = {
        name: types.ModuleType(name)
        for name in ("tpu_sync", "tpu_sync.api", "tpu_sync.api.torch")
    }
    modules["tpu_sync"].api = modules["tpu_sync.api"]
    modules["tpu_sync.api"].torch = modules["tpu_sync.api.torch"]
    modules["tpu_sync.api.torch"].kv_cache_manager = kcm
    modules[kcm.__name__] = kcm
    return patch.dict(sys.modules, modules)


def _worker_config(bytes_per_block, *, num_blocks=1):
    """A per-worker KV cache config as the all-ranks recorder reads it."""
    return SimpleNamespace(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=None,
        kv_cache_tensors=[SimpleNamespace(size=bytes_per_block * num_blocks)],
    )


def _build_spec(
    extra_config,
    *,
    tp_size=4,
    pp_size=1,
    pcp_size=1,
    dp_rank=None,
    dp_rank_local=0,
    dp_index=None,
    groups=None,
    kv_cache_groups=None,
    kv_cache_config=None,
    worker_kv_bytes_per_block=4096,
    tokens_per_block=64,
    patch_geometry=True,
    speculative_config=None,
    additional_config=None,
):
    """A real TPURaidenStoreOffloadingSpec over stub configs. With
    `patch_geometry`, kernel geometry, the block-major contract, and the
    namespace are patched out; without it they are resolved from
    `kv_cache_config`. Under pipeline parallelism the spec needs the recorded
    all-ranks bytes, so every worker is recorded at the stub's 4096 bytes per
    block."""
    from vllm_torchtpu.offload import raiden_store as rs

    if pp_size == 1:
        rs._all_ranks_kv_bytes_per_block = None
    elif rs.all_ranks_kv_bytes_per_block() is None:
        rs.record_all_ranks_kv_bytes_per_block(
            [_worker_config(4096)] * (tp_size * pp_size * pcp_size)
        )
    config = SimpleNamespace(
        extra_config={"cpu_bytes_to_use": 1 << 20, **extra_config},
        enable_kv_cache_events=False,
        groups=groups
        or [SimpleNamespace(group_id=0, tokens_per_block=tokens_per_block)],
        cache=SimpleNamespace(tokens_per_hash=tokens_per_block, blocks_per_chunk=1),
        parallel=SimpleNamespace(
            tp_size=tp_size,
            pp_size=pp_size,
            pcp_size=pcp_size,
            dcp_size=1,
            world_size=tp_size * pp_size * pcp_size,
        ),
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        engine_id="engine",
    )
    vllm_config = MagicMock()
    vllm_config.kv_events_config.enable_kv_cache_events = False
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.model = "org/model"
    vllm_config.model_config.revision = None
    vllm_config.model_config.quantization = None
    vllm_config.cache_config.prefix_caching_hash_algo = "sha256"
    vllm_config.speculative_config = speculative_config
    vllm_config.additional_config = additional_config or {}
    vllm_config.parallel_config.data_parallel_rank = (
        (0 if dp_rank_local is None else dp_rank_local) if dp_rank is None else dp_rank
    )
    vllm_config.parallel_config.data_parallel_rank_local = dp_rank_local
    vllm_config.parallel_config.data_parallel_index = (
        vllm_config.parallel_config.data_parallel_rank if dp_index is None else dp_index
    )
    if kv_cache_config is None:
        kv_cache_config = SimpleNamespace(
            kv_cache_groups=kv_cache_groups
            or [SimpleNamespace(kv_cache_spec=object())],
            kv_cache_tensors=[object()],
        )
    with contextlib.ExitStack() as stack:
        if patch_geometry:
            stack.enter_context(
                patch.object(
                    rs,
                    "resolve_kernel_geometry",
                    return_value=(16, (16, 2, 2, 8), "bfloat16", 64),
                )
            )
            stack.enter_context(
                patch.object(rs, "resolve_block_major_contract", return_value=None)
            )
            stack.enter_context(
                patch.object(rs, "derive_offload_namespace", return_value=b"\0" * 16)
            )
        return rs.TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)


def _get_manager_and_worker(
    spec,
    *,
    tp_rank=2,
    tp_world_size=4,
    pcp_rank=0,
    pcp_world_size=1,
    pp_rank=0,
    pp_world_size=1,
):
    """Build the spec's manager and worker over stubbed parallel groups and
    return the kwargs each was constructed with."""
    with (
        _fake_tpu_sync(FAKE_STORAGE_IMPL),
        patch(
            "vllm_torchtpu.offload.raiden_store.RaidenOffloadingManager"
        ) as manager_cls,
        patch(
            "vllm_torchtpu.offload.raiden_store.RaidenStoreOffloadingWorker"
        ) as worker_cls,
        # World rank 6 is TP rank 2 of the second data parallel replica.
        # The worker must not register under it (see TestWorkerNodeId).
        patch(
            "vllm.distributed.parallel_state.get_world_group",
            return_value=SimpleNamespace(rank_in_group=6),
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
            return_value=tp_world_size,
        ),
        patch("vllm_torchtpu.distributed.pcp.get_pcp_rank", return_value=pcp_rank),
        patch(
            "vllm_torchtpu.distributed.pcp.get_pcp_world_size",
            return_value=pcp_world_size,
        ),
        patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=SimpleNamespace(
                rank_in_group=pp_rank, world_size=pp_world_size
            ),
        ),
    ):
        spec.get_manager()
        spec.get_worker(MagicMock())
    return manager_cls.call_args.kwargs, worker_cls.call_args.kwargs


def _replay_store_kwargs(manager_kwargs):
    """Replay the spec's exact manager kwargs into the real manager over a
    recording KVCacheStore, and return the kwargs the store was built with."""
    from vllm_torchtpu.offload import raiden_store as rs

    store_kwargs: list[dict] = []

    class RecordingKVCacheStore:
        def __init__(self, **kwargs):
            store_kwargs.append(kwargs)
            self.raiden_id = object()
            self.raiden_controller_address = "127.0.0.1:0"
            self.store_server_address = ""

    impl = SimpleNamespace(
        KVCacheStore=RecordingKVCacheStore,
        RaidenId=lambda *args: args,
        BlockStatus=FakeBlockStatus,
        RaidenBlockId=FakeRaidenBlockId,
    )
    with _fake_tpu_sync(impl):
        rs.RaidenOffloadingManager(**manager_kwargs)
    (kwargs,) = store_kwargs
    return kwargs


def _make_scheduler_args(manager, *, block_size: int = 16, hybrid: bool = False):
    """Arguments of TPURaidenOffloadingScheduler for a full-attention model,
    with a Mamba group as well if `hybrid`."""
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.kv_offload.base import OffloadingKVEventsConfig

    attn = FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    groups = [KVCacheGroupSpec(["attn"], attn)]
    tokens_per_block = [block_size]
    spec_groups = [
        SimpleNamespace(
            group_id=0, tokens_per_block=block_size, sliding_window_size_in_chunks=None
        )
    ]
    if hybrid:
        mamba = MambaSpec(
            block_size=block_size,
            shapes=((2, 8),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
        )
        groups.append(KVCacheGroupSpec(["gdn"], mamba))
        tokens_per_block.append(block_size)
        spec_groups.append(
            SimpleNamespace(
                group_id=1, tokens_per_block=block_size, sliding_window_size_in_chunks=1
            )
        )

    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    # Only the fields the scheduler reads; the store spec's sizing and
    # control plane play no part in a lookup.
    spec = SimpleNamespace(
        config=SimpleNamespace(groups=spec_groups),
        blocks_per_chunk=1,
        tokens_per_block=tokens_per_block,
        tokens_per_hash=block_size,
        offload_prompt_only=False,
        extra_config={},
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda: manager,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None, enable_prefix_caching=True
        ),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
        parallel_config=SimpleNamespace(world_size=2, decode_context_parallel_size=1),
    )
    return spec, vllm_config, kv_cache_config


def _make_real_scheduler(manager, *, block_size: int = 16, hybrid: bool = False):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    return TPURaidenOffloadingScheduler(
        *_make_scheduler_args(manager, block_size=block_size, hybrid=hybrid)
    )


def _make_hashed_request(
    req_id: str, prompt_tokens: int, block_size: int = 16, first_token: int = 0
):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, 2)
    return Request(
        req_id,
        list(range(first_token, first_token + prompt_tokens)),
        params,
        None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


if __name__ == "__main__":
    unittest.main()
