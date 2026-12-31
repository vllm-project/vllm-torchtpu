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
"""The hybrid KV coordinator speedups are exact.

See `vllm_torchtpu.core.kv_coord_replay`. A randomized scheduler-like driver
(admissions with full and partial prefix hits, chunked prefill, speculative
decode steps with random acceptance, finishes, preemptions and allocation
failures) runs twice on the same seed: once with upstream vLLM, once with
model_features ``kv_coord_tail_scan`` and ``kv_coord_group_replay``. Every
allocation result, every prefix hit, and after every step every manager's
per-request state, every block's refcount and hash, the free queue order and
the pool's hash map must be identical.

``test_microbench`` prints CPU timings at the Qwen3.8 layout (37 Mamba
"align" groups + one attention group, block 512, hash 128); run with ``-s``.
"""

import random
from collections import deque
from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import model_features
from vllm_torchtpu.core import kv_coord_replay

_TOUCHED = (
    (KVCacheCoordinator, "__init__"),
    (HybridKVCacheCoordinator, "remove_skipped_blocks"),
    (HybridKVCacheCoordinator, "get_num_blocks_to_allocate"),
    (HybridKVCacheCoordinator, "allocate_new_blocks"),
    (HybridKVCacheCoordinator, "cache_blocks"),
    (HybridKVCacheCoordinator, "free"),
    (HybridKVCacheCoordinator, "pop_blocks_for_free"),
    (KVCacheCoordinator, "free"),
    (KVCacheCoordinator, "pop_blocks_for_free"),
    (MambaManager, "_get_num_evictable_blocks"),
    (MambaManager, "cache_blocks"),
    (MambaManager, "_remove_blocks_in_range"),
    (MambaManager, "remove_skipped_blocks"),
    (MambaManager, "pop_blocks_for_free"),
    (MambaManager, "_needs_internal_checkpoint"),
    (MambaManager, "get_num_blocks_to_allocate"),
    (MambaManager, "new_step_starts"),
    (BlockPool, "get_cached_block"),
    (BlockPool, "_insert_block_hash"),
)
_ABSENT = object()


@pytest.fixture
def restore():
    """Put every class attribute the patches touch back as it was."""
    saved = [(o, n, o.__dict__.get(n, _ABSENT)) for o, n in _TOUCHED]
    # Start from upstream: earlier tests in this process may have patched.
    import inspect

    for owner, name, raw in saved:
        if raw is not _ABSENT and inspect.isfunction(raw):
            setattr(owner, name, inspect.unwrap(raw))
    yield
    for owner, name, raw in saved:
        if raw is _ABSENT:
            if name in owner.__dict__:
                delattr(owner, name)
        else:
            setattr(owner, name, raw)


def _install_kv_coord(monkeypatch, tail: bool, replay: bool):
    turn_on(monkeypatch, kv_coord_tail_scan=tail, kv_coord_group_replay=replay)
    kv_coord_replay.patch_kv_coord()
    # The speedups install when the first coordinator is built.
    _manager(num_mamba=2, block=16, hash_block=16, num_blocks=64)
    if tail:
        assert getattr(
            MambaManager._get_num_evictable_blocks, kv_coord_replay._PATCH_FLAG, False
        )
    if replay:
        assert getattr(
            HybridKVCacheCoordinator.remove_skipped_blocks,
            kv_coord_replay._PATCH_FLAG,
            False,
        )


def _manager(
    *,
    num_mamba: int,
    block: int,
    hash_block: int,
    num_blocks: int,
    spec_blocks: int = 0,
    checkpoint: bool = False,
    attention_at: int = -1,
    two_specs: bool = False,
    retention_interval=None,
    use_eagle: bool = False,
) -> KVCacheManager:
    init_none_hash(sha256)
    attention = FullAttentionSpec(
        block_size=block, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    groups = []
    for g in range(num_mamba):
        shapes = ((1, 64),) if not (two_specs and g % 3 == 2) else ((2, 32),)
        state = MambaSpec(
            block_size=block,
            shapes=shapes,
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
            page_size_padded=attention.page_size_bytes,
            num_speculative_blocks=spec_blocks,
            num_prefill_checkpoint_blocks=1 if checkpoint else 0,
            prefill_checkpoint_alignment=hash_block if checkpoint else None,
        )
        groups.append(KVCacheGroupSpec([f"state{g}"], state))
    position = len(groups) if attention_at < 0 else attention_at
    groups.insert(position, KVCacheGroupSpec(["attention"], attention))
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        config,
        max_model_len=1 << 20,
        scheduler_block_size=block,
        hash_block_size=hash_block,
        enable_caching=True,
        use_eagle=use_eagle,
    )


def _ids(value):
    if isinstance(value, KVCacheBlock):
        return ("B", value.block_id)
    if isinstance(value, dict):
        return sorted(((repr(k), _ids(v)) for k, v in value.items()), key=repr)
    if isinstance(value, set):
        return sorted(repr(_ids(v)) for v in value)
    if isinstance(value, (list, tuple, deque)):
        return [_ids(v) for v in value]
    if isinstance(value, (int, float, str, bool, type(None), bytes)):
        return value
    return repr(type(value))


def _fingerprint(manager: KVCacheManager):
    coordinator = manager.coordinator
    pool = coordinator.block_pool
    managers = []
    for m in coordinator.single_type_managers:
        state = {}
        for name, value in sorted(m.__dict__.items()):
            if name in ("block_pool", "kv_cache_spec", "_null_block"):
                continue
            state[name] = _ids(value)
        managers.append(state)
    blocks = [
        (b.block_id, b.ref_cnt, repr(b.block_hash), b.block_hash_num_tokens)
        for b in pool.blocks
    ]
    free = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    cached = _ids(pool.cached_block_hash_to_block._cache)
    return managers, blocks, free, cached, pool.get_num_free_blocks()


def _scenario(seed: int, config: dict, steps: int, *, check_every: int = 1):
    """Drive the manager like the scheduler; return the full trace."""
    rng = random.Random(seed)
    m = _manager(**config)
    B = config["block"]
    H = config["hash_block"]
    K = config.get("spec_blocks", 0)
    hasher = get_request_block_hasher(H, sha256)
    prefixes = [
        [
            rng.randrange(5000)
            for _ in range(rng.choice((2, 3, 5)) * B + rng.randrange(B))
        ]
        for _ in range(4)
    ]
    trace = []
    waiting: deque = deque()
    running: dict = {}
    next_id = 0

    def chunk_end(req, start):
        n = req.num_tokens
        end = min(n, start + rng.choice((H, 2 * H, B, 2 * B, 4 * B)))
        if end < n:
            aligned = end // B * B
            end = aligned if aligned > start else min(n, (start // B + 1) * B)
        return end

    for step in range(steps):
        m.new_step_starts()
        if rng.random() < 0.6 and len(waiting) + len(running) < 10:
            p = rng.choice(prefixes)
            cut = rng.randrange(len(p) // 2, len(p) + 1)
            tail = [rng.randrange(5000) for _ in range(rng.randrange(0, 2 * B))]
            toks = p[:cut] + tail
            while len(toks) < 2:
                toks.append(7)
            waiting.append(
                Request(
                    f"r{next_id}",
                    toks,
                    SamplingParams(max_tokens=1 << 20),
                    None,
                    block_hasher=hasher,
                )
            )
            next_id += 1

        for rid in list(running):
            req = running[rid]
            u = rng.random()
            if u < 0.03:
                m.free(req)
                trace.append(("finish", rid))
                del running[rid]
                continue
            if u < 0.06:
                m.free(req)
                req.status = RequestStatus.PREEMPTED
                req.num_computed_tokens = 0
                waiting.appendleft(req)
                trace.append(("preempt", rid))
                del running[rid]
                continue
            c = req.num_computed_tokens
            if c < req.num_tokens - 1 or (c < req.num_tokens and c == 0):
                end = chunk_end(req, c)
                out = m.allocate_slots(req, end - c, num_lookahead_tokens=K)
                trace.append(("chunk", rid, c, end, out and out.get_block_ids()))
                if out is None:
                    m.free(req)
                    req.status = RequestStatus.PREEMPTED
                    req.num_computed_tokens = 0
                    waiting.appendleft(req)
                    del running[rid]
                    continue
                req.num_computed_tokens = end
                if end == req.num_tokens:
                    req.append_output_token_ids([rng.randrange(5000)])
                continue
            # Decode: one verified token plus K drafts.
            drafts = K
            out = m.allocate_slots(req, 1 + drafts, num_lookahead_tokens=K)
            trace.append(("decode", rid, c, out and out.get_block_ids()))
            if out is None:
                m.free(req)
                req.status = RequestStatus.PREEMPTED
                req.num_computed_tokens = 0
                waiting.appendleft(req)
                del running[rid]
                continue
            accepted = rng.randint(0, drafts)
            req.num_computed_tokens = c + 1 + accepted
            req.append_output_token_ids(
                [rng.randrange(5000) for _ in range(1 + accepted)]
            )

        budget = 2
        while waiting and budget:
            budget -= 1
            req = waiting[0]
            blocks, hit, junction = m.get_computed_blocks(req)
            if hasattr(req, "shared_prefix_boundary"):
                req.shared_prefix_boundary = junction
            start = hit
            end = chunk_end(req, start) if start < req.num_tokens else req.num_tokens
            if end <= start:
                end = min(req.num_tokens, start + 1)
            trace.append(("hit", req.request_id, hit, junction, blocks.get_block_ids()))
            out = m.allocate_slots(
                req,
                end - start,
                num_new_computed_tokens=hit,
                new_computed_blocks=blocks,
                num_lookahead_tokens=K,
            )
            trace.append(
                ("admit", req.request_id, start, end, out and out.get_block_ids())
            )
            if out is None:
                break
            waiting.popleft()
            req.status = RequestStatus.RUNNING
            req.num_computed_tokens = end
            if end == req.num_tokens:
                req.append_output_token_ids([rng.randrange(5000)])
            running[req.request_id] = req

        if step % check_every == 0:
            trace.append(("state", step, _fingerprint(m)))
    for req in list(running.values()):
        m.free(req)
    trace.append(("end", _fingerprint(m)))
    return trace, m


_CONFIGS = {
    # Qwen4Exp order: state groups first; fine-grained (partial) hits.
    "mamba_first": dict(num_mamba=9, block=64, hash_block=16, num_blocks=420),
    # MTP scratch blocks and an internal prefill checkpoint (tail fold).
    "spec_ckpt": dict(
        num_mamba=9,
        block=64,
        hash_block=16,
        num_blocks=420,
        spec_blocks=2,
        checkpoint=True,
        use_eagle=True,
    ),
    # Attention between the state groups: followers are not contiguous.
    "interleaved": dict(
        num_mamba=8,
        block=64,
        hash_block=16,
        num_blocks=380,
        attention_at=3,
        spec_blocks=1,
    ),
    # Two same-spec sets; tight pool, so allocations fail and preempt.
    "two_specs_tight": dict(
        num_mamba=9,
        block=64,
        hash_block=16,
        num_blocks=170,
        two_specs=True,
    ),
    # Block-aligned hits only (hash == block).
    "coarse": dict(num_mamba=6, block=32, hash_block=32, num_blocks=300),
}


# Prefix-cache retention interval: upstream default (None), 0 (Mamba state
# kept only at the prompt end) and a positive interval.
@pytest.mark.parametrize("retention_interval", [None, 0, 64])
@pytest.mark.parametrize("config_name", sorted(_CONFIGS))
def test_flags_on_equal_flags_off(
    restore, monkeypatch, config_name, retention_interval
):
    config = dict(_CONFIGS[config_name], retention_interval=retention_interval)
    seeds = (1, 2, 3)
    steps = 160
    off = [_scenario(s, config, steps)[0] for s in seeds]
    _install_kv_coord(monkeypatch, tail=True, replay=True)
    skips = runs = 0
    for s, expected in zip(seeds, off):
        got, m = _scenario(s, config, steps)
        plan = m.coordinator.__dict__[kv_coord_replay._PLAN_ATTR]
        assert plan is not None
        skips += plan.skips
        runs += plan.runs
        assert len(got) == len(expected)
        for i, (a, b) in enumerate(zip(got, expected)):
            assert a == b, f"seed {s}: first difference at trace entry {i}: {b[:2]}"
    # The replay path really ran: most leader calls skipped their followers.
    assert skips > runs > 0, (skips, runs)


def test_flags_off_installs_nothing(restore, monkeypatch):
    before = {(o, n): o.__dict__.get(n, _ABSENT) for o, n in _TOUCHED}
    _install_kv_coord(monkeypatch, tail=False, replay=False)
    after = {(o, n): o.__dict__.get(n, _ABSENT) for o, n in _TOUCHED}
    # Only the coordinator constructor is wrapped, and it calls upstream's.
    init = after.pop((KVCacheCoordinator, "__init__"))
    assert init.__wrapped__ is before.pop((KVCacheCoordinator, "__init__"))
    assert before == after


def test_features_known_only_after_arming_still_install(restore, monkeypatch):
    """A boundary can arm the patch before the process has its features (a
    config without a model came first): the first coordinator built after
    they are on still gets both speedups."""
    model_features.configure(SimpleNamespace(model_config=None))
    kv_coord_replay.patch_kv_coord()
    _manager(num_mamba=2, block=16, hash_block=16, num_blocks=64)
    assert not getattr(
        MambaManager._get_num_evictable_blocks, kv_coord_replay._PATCH_FLAG, False
    )
    _install_kv_coord(monkeypatch, tail=True, replay=True)


def test_tail_scan_matches_full_count(restore, monkeypatch):
    _install_kv_coord(monkeypatch, tail=True, replay=False)
    base = SingleTypeKVCacheManager._get_num_evictable_blocks.__func__
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    null = pool.null_block
    rng = random.Random(0)
    for _ in range(3000):
        n = rng.randrange(0, 12)
        blocks = []
        for _ in range(n):
            u = rng.random()
            if u < 0.5:
                blocks.append(null)
            else:
                b = KVCacheBlock(rng.randrange(1, 15), ref_cnt=rng.choice((0, 0, 1, 2)))
                if u > 0.95:
                    b.is_null = True  # a null-flagged block that is not the null
                blocks.append(b)
        if rng.random() < 0.5:
            # The Mamba hit shape: nulls then one state block.
            k = rng.randrange(0, 10)
            blocks = [null] * k + [KVCacheBlock(3, ref_cnt=rng.choice((0, 1)))]
        # A deque takes the full-sum fallback.
        for seq in (blocks, tuple(blocks), deque(blocks)):
            assert MambaManager._get_num_evictable_blocks(seq) == base(
                MambaManager, seq
            )


def test_upstream_drift_disables(restore, monkeypatch):
    monkeypatch.setattr(
        kv_coord_replay, "_UPSTREAM_SOURCES", {"cache_blocks": "0" * 16}
    )
    turn_on(monkeypatch, kv_coord_tail_scan=False, kv_coord_group_replay=True)
    kv_coord_replay.patch_kv_coord()
    _manager(num_mamba=2, block=16, hash_block=16, num_blocks=64)
    assert not getattr(
        HybridKVCacheCoordinator.remove_skipped_blocks,
        kv_coord_replay._PATCH_FLAG,
        False,
    )


def test_tail_scan_upstream_drift_disables(restore, monkeypatch):
    monkeypatch.setattr(kv_coord_replay, "_UPSTREAM_EVICTABLE", "0" * 16)
    before = MambaManager.__dict__.get("_get_num_evictable_blocks", _ABSENT)
    turn_on(monkeypatch, kv_coord_tail_scan=True)
    kv_coord_replay.patch_kv_coord()
    _manager(num_mamba=2, block=16, hash_block=16, num_blocks=64)
    assert MambaManager.__dict__.get("_get_num_evictable_blocks", _ABSENT) is before
    assert not getattr(
        MambaManager._get_num_evictable_blocks, kv_coord_replay._PATCH_FLAG, False
    )


def test_equivalence_check_catches_a_wrong_skip(restore, monkeypatch):
    """Negative control: replaying the leader with no checks at all (always
    skip the followers) must be caught by the comparison."""
    config = dict(_CONFIGS["mamba_first"], retention_interval=None)
    expected = _scenario(1, config, 80)[0]
    _install_kv_coord(monkeypatch, tail=True, replay=True)
    monkeypatch.setattr(
        kv_coord_replay._Plan, "decide", lambda self, *args, **kwargs: True
    )
    got = _scenario(1, config, 80)[0]
    assert got != expected


def _run_fresh_process(code: str) -> str:
    """Run `code` in a fresh interpreter (no patch applied yet); return stdout."""
    import os
    import pathlib
    import subprocess
    import sys

    env = dict(
        os.environ,
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        JAX_PLATFORMS="cpu",
        PYTHONPATH=os.pathsep.join(
            [str(pathlib.Path(__file__).parents[1]), os.environ.get("PYTHONPATH", "")]
        ),
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


_CHECK_INSTALLED = """
import torch
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator as H
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager as M
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec,
)
flag = "_tpu_kv_coord_patch"
assert not getattr(H.allocate_new_blocks, flag, False)
init_none_hash(sha256)
attention = FullAttentionSpec(
    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float32
)
groups = [KVCacheGroupSpec(["attention"], attention)] + [
    KVCacheGroupSpec([f"state{g}"], MambaSpec(
        block_size=16, shapes=((1, 64),), dtypes=(torch.float32,),
        mamba_cache_mode="align", page_size_padded=attention.page_size_bytes,
    ))
    for g in range(2)
]
KVCacheManager(
    KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
    max_model_len=1 << 20, scheduler_block_size=16, hash_block_size=16,
    enable_caching=True,
)
assert getattr(H.allocate_new_blocks, flag, False)
assert getattr(M._get_num_evictable_blocks, flag, False)
print("installed")
"""


def test_engine_core_stage_installs_with_flags():
    """The registry arms both patches in a fresh engine-core process, and the
    first coordinator it builds installs them."""
    code = """
import pytest
from model_features_test_utils import turn_on
from vllm_torchtpu import patch_registry
turn_on(pytest.MonkeyPatch(), kv_coord_tail_scan=True, kv_coord_group_replay=True)
patch_registry.apply("engine_core")
assert "vllm_torchtpu.core.kv_coord_replay:patch_kv_coord" in patch_registry._applied
"""
    assert "installed" in _run_fresh_process(code + _CHECK_INSTALLED)


def test_features_after_a_model_less_boundary_still_install():
    """A config without a model first (`configure` ignores it, as
    `check_and_update_config(VllmConfig())` does): the patch is armed at that
    boundary, and the coordinator the engine core builds once its features are
    on gets both speedups."""
    code = """
from types import SimpleNamespace
import pytest
from model_features_test_utils import turn_on
from vllm_torchtpu import model_features, patch_registry
model_features.configure(SimpleNamespace(model_config=None))
patch_registry.apply("platform_activation")
assert "vllm_torchtpu.core.kv_coord_replay:patch_kv_coord" in patch_registry._applied
turn_on(pytest.MonkeyPatch(), kv_coord_tail_scan=True, kv_coord_group_replay=True)
patch_registry.apply("engine_core")
"""
    assert "installed" in _run_fresh_process(code + _CHECK_INSTALLED)
