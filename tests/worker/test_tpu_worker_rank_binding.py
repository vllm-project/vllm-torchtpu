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
"""Tests for rank -> TPU device binding.

The property under test is that ``LOCAL_RANK`` is passed through untouched.
It selects the physical chip -- torch_tpu copies it into
``TPU_VISIBLE_CHIPS`` -- so permuting it silently moves a rank onto a
different chip. These tests keep topology concerns out of this layer: ring
ordering belongs to the PCP group's rank order, which builds the mesh axis the
ring kernel walks.
"""

from types import SimpleNamespace

import pytest
from vllm.config import ParallelConfig

from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.worker import tpu_rank_binding as binding


def _parallel_config(**kwargs):
    # Cannot use real ParallelConfig instance directly because world_size is
    # derived (pp*tp*pcp), not independently settable, and several tests here
    # deliberately hold it independent from prefill_context_parallel_size to
    # test get_tpu_worker_binding's own remap math across combinations the real
    # class wouldn't itself construct.
    values = vars(ParallelConfig(tensor_parallel_size=8)).copy()
    values["prefill_context_parallel_size"] = 8
    values.update(kwargs)
    # Single-host tests: local chip count equals the full TP world size
    # unless a test explicitly overrides it (e.g. to simulate --nnodes > 1).
    values.setdefault("local_world_size", values["world_size"])
    return SimpleNamespace(**values)


@pytest.mark.parametrize("rank", range(8))
def test_local_rank_is_identity_under_pcp(rank):
    """LOCAL_RANK must equal the native local rank for every rank.

    Regression guard for the removed remap: any permutation here rebinds ranks
    onto different chips. The whole range is checked rather than one rank,
    because a permutation can leave some points fixed.
    """
    b = binding.get_tpu_worker_binding(
        _parallel_config(), rank=rank, local_rank=rank, env={}
    )

    assert b.as_env()["LOCAL_RANK"] == str(rank)
    assert b.init_local_rank == rank
    assert b.native_local_rank == rank


def test_binding_does_not_depend_on_pcp_size():
    """PCP size must not influence chip binding.

    Data sharding is keyed on pcp_rank; device binding is not. Making the two
    covary is exactly the coupling this change removed.
    """
    bindings = {}
    for pcp in (1, 2, 4, 8):
        bindings[pcp] = binding.get_tpu_worker_binding(
            _parallel_config(prefill_context_parallel_size=pcp),
            rank=6,
            local_rank=6,
            env={},
        ).as_env()

    assert len({tuple(sorted(b.items())) for b in bindings.values()}) == 1
    assert bindings[8]["LOCAL_RANK"] == "6"


def test_spawned_worker_binding_uses_inherited_local_rank():
    """A spawned PCP worker adopts the LOCAL_RANK its parent handed it."""
    b = binding.get_tpu_worker_binding(
        _parallel_config(enable_expert_parallel=True),
        rank=2,
        local_rank=2,
        env={
            "LOCAL_RANK": "6",
            "LOCAL_WORLD_SIZE": "8",
        },
        use_spawned_pcp_local_rank=True,
    )

    assert b.as_env() == {
        "RANK": "2",
        "LOCAL_RANK": "6",
        "WORLD_SIZE": "8",
        "LOCAL_WORLD_SIZE": "8",
    }
    assert b.init_local_rank == 6


def test_spawned_worker_binding_rejects_out_of_range_local_rank():
    with pytest.raises(ValueError, match="out of range"):
        binding.get_tpu_worker_binding(
            _parallel_config(),
            rank=0,
            local_rank=0,
            env={"LOCAL_RANK": "99"},
            use_spawned_pcp_local_rank=True,
        )


def test_spawned_pcp_without_local_rank_env_uses_local_rank_arg():
    """When LOCAL_RANK is not in env (e.g. under Ray), use local_rank arg
    and LOCAL_WORLD_SIZE.
    """
    b = binding.get_tpu_worker_binding(
        _parallel_config(),
        rank=2,
        local_rank=3,
        env={"LOCAL_WORLD_SIZE": "8"},
        use_spawned_pcp_local_rank=True,
    )

    assert b.local_rank == 3
    assert b.init_local_rank == 3
    assert b.local_world_size == 8
    assert b.as_env()["LOCAL_RANK"] == "3"
    assert b.as_env()["LOCAL_WORLD_SIZE"] == "8"


def test_spawned_pcp_without_local_rank_env_under_ep_uses_local_rank_arg():
    """Under EP with DP>1, absence of LOCAL_RANK uses native_local_rank and
    LOCAL_WORLD_SIZE.
    """
    env = {
        "TORCH_TPU_DP_SIZE": "2",
        "LOCAL_WORLD_SIZE": "8",
    }
    pc = _parallel_config(
        world_size=4,
        data_parallel_size=2,
        data_parallel_index=1,
        data_parallel_rank_local=1,
        prefill_context_parallel_size=4,
        enable_expert_parallel=True,
    )

    b = binding.get_tpu_worker_binding(
        pc,
        rank=2,
        local_rank=3,
        env=env,
        use_spawned_pcp_local_rank=True,
    )

    # native_local_rank = dp_rank_local * world_size + local_rank = 1 * 4 + 3 = 7
    assert b.local_rank == 7
    assert b.init_local_rank == 7
    assert b.native_local_rank == 7
    assert b.as_env()["LOCAL_RANK"] == "7"


def test_spawned_pcp_with_empty_local_rank_env_uses_local_rank_arg():
    """Empty LOCAL_RANK string in env is treated as absent."""
    b = binding.get_tpu_worker_binding(
        _parallel_config(),
        rank=2,
        local_rank=3,
        env={"LOCAL_RANK": "", "LOCAL_WORLD_SIZE": "8"},
        use_spawned_pcp_local_rank=True,
    )

    assert b.local_rank == 3
    assert b.init_local_rank == 3
    assert b.local_world_size == 8
    assert b.as_env()["LOCAL_RANK"] == "3"
    assert b.as_env()["LOCAL_WORLD_SIZE"] == "8"


def test_repeated_binding_with_offset_does_not_compound_local_world_size():
    """Repeated get_tpu_worker_binding calls sharing env (parent spawn loop +
    child init_device) must not re-add TPU_LOCAL_RANK_OFFSET into
    LOCAL_WORLD_SIZE.
    """
    pc = _parallel_config(
        world_size=2,
        local_world_size=2,
        prefill_context_parallel_size=1,
        data_parallel_size=1,
    )
    env = {"TPU_LOCAL_RANK_OFFSET": "4"}

    for rank in (0, 1):
        parent_binding = binding.get_tpu_worker_binding(
            pc, rank=rank, local_rank=rank, env=env
        )
        env.update(parent_binding.as_env())
        child_binding = binding.get_tpu_worker_binding(
            pc,
            rank=rank,
            local_rank=rank,
            env=dict(env),
            use_spawned_pcp_local_rank=True,
        )
        assert parent_binding.local_rank == 4 + rank
        assert parent_binding.local_world_size == 6
        assert child_binding.local_rank == 4 + rank
        assert child_binding.local_world_size == 6


def test_dp_binding_applies_offset_without_remapping():
    """Under DP the rank shifts by the DP block and the chip offset.

    Both are positional bookkeeping, not topology: local_rank stays
    dp_rank*world + local_rank, plus TPU_LOCAL_RANK_OFFSET.
    """
    env = {
        "TORCH_TPU_DP_SIZE": "2",
        "TPU_LOCAL_RANK_OFFSET": "1",
    }
    pc = _parallel_config(
        world_size=4,
        data_parallel_size=1,
        data_parallel_rank=0,
        data_parallel_index=1,
        # Single-host DP: run_engine_core sets this equal to
        # the global DP rank, since every replica is local.
        data_parallel_rank_local=1,
        prefill_context_parallel_size=4,
        enable_expert_parallel=True,
    )

    b = binding.get_tpu_worker_binding(pc, rank=2, local_rank=2, env=env)

    assert b.dp_rank == 1
    assert b.as_env() == {
        "RANK": "6",
        "LOCAL_RANK": "7",  # offset 1 + native 6
        "WORLD_SIZE": "8",
        "LOCAL_WORLD_SIZE": "9",
    }
    assert b.init_rank == 2
    assert b.init_world_size == 4
    assert b.init_local_rank == 6
    assert b.native_local_rank == 6


def test_dense_dp_binding_keeps_native_local_rank_dp_aware_but_stays_local():
    # Dense (non-EP) DP replicas have no cross-rank collective, so each
    # bootstraps its own, replica-local torch_tpu slice: rank/world_size
    # must stay local to the replica (unlike the flattened EP case above).
    # But native_local_rank -- the physical chip-selection ordinal
    # TPUWorker uses for TPU_VISIBLE_CHIPS/TPU_VISIBLE_DEVICES -- must still
    # be offset by dp_rank, or two independent replicas' same-tp-rank
    # workers resolve to the same physical chip and collide. Regression
    # test: this exact bug was introduced twice by well-intentioned
    # simplifications of get_tpu_worker_binding.
    bindings = {}
    for dp_rank in (0, 1):
        pc = _parallel_config(
            world_size=2,
            data_parallel_size=2,
            data_parallel_index=dp_rank,
            enable_expert_parallel=False,
            prefill_context_parallel_size=1,
        )
        for tp_rank in (0, 1):
            bindings[(dp_rank, tp_rank)] = binding.get_tpu_worker_binding(
                pc, rank=tp_rank, local_rank=tp_rank, env={}
            )

    native_local_ranks = [b.native_local_rank for b in bindings.values()]
    assert len(set(native_local_ranks)) == 4, (
        f"expected 4 distinct chip-selection ordinals, got {bindings}"
    )
    assert bindings[(0, 0)].native_local_rank == 0
    assert bindings[(0, 1)].native_local_rank == 1
    assert bindings[(1, 0)].native_local_rank == 2
    assert bindings[(1, 1)].native_local_rank == 3

    for (dp_rank, tp_rank), b in bindings.items():
        assert b.dp_rank == dp_rank
        assert b.rank == tp_rank
        assert b.world_size == 2, "non-EP DP must stay replica-local"


def test_dp_binding_rejects_unresolved_data_parallel_index():
    # data_parallel_index is resolved by ParallelConfig.__post_init__; an
    # unresolved index under DP must fail loudly instead of being defaulted.
    pc = _parallel_config(
        data_parallel_size=2, data_parallel_index=None, enable_expert_parallel=True
    )

    with pytest.raises(AssertionError, match="data_parallel_index"):
        binding.get_tpu_worker_binding(pc, rank=0, local_rank=0, env={})


def test_no_remap_surface_remains():
    """The remap API is gone, not merely unused.

    A dormant remap left importable invites a caller to resurrect the
    device-binding-layer fix this change removed.
    """
    for name in (
        "compute_pcp_local_rank_remap",
        "set_pcp_local_rank_remap",
        "ensure_pcp_local_rank_remap",
        "probe_pcp_local_rank_remap",
        "get_pcp_worker_local_rank_env",
    ):
        assert not hasattr(binding, name), f"{name} should have been removed"


def test_executor_slice_binding_overrides_single_host_dp_layout():
    # Multihost DP: the slice-global rank of a worker is not
    # dp_rank * world_size + rank, because the DP shards are spread across
    # hosts. The executor hands the worker its real placement instead.
    env = {
        "TORCH_TPU_DP_SIZE": "4",
        **binding.slice_binding_env(
            rank=9, local_rank=1, world_size=16, local_world_size=8
        ),
    }
    pc = _parallel_config(
        world_size=4,
        data_parallel_size=4,
        data_parallel_index=2,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
    )

    b = binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env)

    assert b.as_env() == {
        "RANK": "9",
        "LOCAL_RANK": "1",
        "WORLD_SIZE": "16",
        "LOCAL_WORLD_SIZE": "8",
    }
    # vLLM's own distributed init stays per-engine.
    assert b.init_rank == 1
    assert b.init_world_size == 4
    assert b.init_local_rank == 1
    assert b.dp_rank == 2
    assert b.dp_size == 4


def test_executor_slice_binding_applies_local_rank_offset():
    env = {
        "TORCH_TPU_DP_SIZE": "2",
        "TPU_LOCAL_RANK_OFFSET": "2",
        **binding.slice_binding_env(
            rank=3, local_rank=1, world_size=4, local_world_size=2
        ),
    }
    pc = _parallel_config(
        world_size=2,
        data_parallel_size=2,
        data_parallel_index=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
    )

    b = binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env)

    assert b.local_rank == 3
    assert b.local_world_size == 4
    assert b.local_rank_offset == 2


def test_executor_slice_binding_ignored_without_dp():
    env = binding.slice_binding_env(
        rank=9, local_rank=1, world_size=16, local_world_size=8
    )
    pc = _parallel_config(
        world_size=4,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
    )

    b = binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env)

    assert b.rank == 1
    assert b.world_size == 4


def test_partial_executor_slice_binding_is_rejected():
    env = {
        "TORCH_TPU_DP_SIZE": "2",
        binding.SLICE_RANK_ENV: "3",
        binding.SLICE_WORLD_SIZE_ENV: "4",
    }
    pc = _parallel_config(
        world_size=2,
        data_parallel_size=2,
        data_parallel_index=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
    )

    with pytest.raises(ValueError, match="incomplete"):
        binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"world_size": 8}, "does not match"),
        ({"rank": 4}, "out of range"),
        ({"local_rank": 2}, "out of range"),
    ],
)
def test_executor_slice_binding_rejects_inconsistent_geometry(overrides, message):
    values = {
        "rank": 3,
        "local_rank": 1,
        "world_size": 4,
        "local_world_size": 2,
    }
    values.update(overrides)
    env = {"TORCH_TPU_DP_SIZE": "2", **binding.slice_binding_env(**values)}
    pc = _parallel_config(
        world_size=2,
        data_parallel_size=2,
        data_parallel_index=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
    )

    with pytest.raises(ValueError, match=message):
        binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env)


def test_executor_slice_binding_rejects_pcp():
    env = {
        "TORCH_TPU_DP_SIZE": "2",
        **binding.slice_binding_env(
            rank=3, local_rank=1, world_size=8, local_world_size=4
        ),
    }
    pc = _parallel_config(
        world_size=4,
        data_parallel_size=2,
        data_parallel_index=1,
        prefill_context_parallel_size=2,
        enable_expert_parallel=True,
    )

    with pytest.raises(NotImplementedError, match="context parallelism"):
        binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env)


def _one_device_engine_config(**kwargs):
    """An engine that runs no collective: one device, so TP=1 and no PCP."""
    return _parallel_config(
        world_size=1,
        local_world_size=1,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
        **kwargs,
    )


def _slice_addresses(num_devices):
    return ",".join(f"localhost:{29500 + i}" for i in range(num_devices))


def _one_device_topology(monkeypatch, available):
    monkeypatch.setattr(
        TpuPlatform, "has_tpu_topology", classmethod(lambda cls, world_size: available)
    )


@pytest.mark.parametrize(
    ("num_addresses", "offset", "num_workers", "expected"),
    [
        # No list from a launcher, or a list of the server's own size: the
        # server's workers are the slice.
        (0, 0, 8, 8),
        (8, 0, 8, 8),
        # Two servers share an 8-device slice: 7 replicas, then 1 engine.
        (8, 0, 7, 8),
        (8, 7, 1, 8),
        # Two servers with a slice each, the second one placed at device 4.
        (4, 4, 4, 4),
        # A list that cannot hold this server at its offset is not its slice.
        (8, 2, 7, 7),
    ],
)
def test_host_slice_size(num_addresses, offset, num_workers, expected):
    env = {"TPU_LOCAL_RANK_OFFSET": str(offset)}
    if num_addresses:
        env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = _slice_addresses(num_addresses)

    assert binding.get_host_slice_size(num_workers, env) == expected


def test_dense_dp_without_one_device_topology_bootstraps_the_dp_slice(monkeypatch):
    """TP=1 replicas on a dual-core TPU: each is one rank of the DP-wide slice.

    TorchTPU cannot bootstrap one device of a dual-core chip alone, so the
    replica takes RANK/WORLD_SIZE of the whole slice. It still runs no
    collective, so vLLM keeps a world of this one engine.
    """
    _one_device_topology(monkeypatch, available=False)
    env = {"TORCH_TPU_SLICEBUILDER_ADDRESSES": _slice_addresses(8)}

    for dp_rank in range(8):
        pc = _one_device_engine_config(
            data_parallel_size=8, data_parallel_index=dp_rank
        )
        b = binding.get_tpu_worker_binding(pc, rank=0, local_rank=0, env=env)

        assert b.host_slice
        assert b.as_env() == {
            "RANK": str(dp_rank),
            "LOCAL_RANK": str(dp_rank),
            "WORLD_SIZE": "8",
            "LOCAL_WORLD_SIZE": "8",
        }
        assert (b.init_rank, b.init_world_size, b.init_local_rank) == (0, 1, 0)


def test_dense_dp_with_one_device_topology_stays_replica_local(monkeypatch):
    """Where one device is a valid slice, each replica keeps its own slice."""
    _one_device_topology(monkeypatch, available=True)
    pc = _one_device_engine_config(data_parallel_size=8, data_parallel_index=3)

    b = binding.get_tpu_worker_binding(
        pc,
        rank=0,
        local_rank=0,
        env={"TORCH_TPU_SLICEBUILDER_ADDRESSES": _slice_addresses(8)},
    )

    assert not b.host_slice
    assert b.world_size == 1
    assert b.native_local_rank == 3


@pytest.mark.parametrize("one_device_topology", [True, False])
def test_servers_that_share_a_slice_take_disjoint_ranks(
    monkeypatch, one_device_topology
):
    """7 replicas at offset 0 and one engine at offset 7 fill an 8-device slice.

    The launcher's address list decides this, on any TPU generation.
    """
    _one_device_topology(monkeypatch, available=one_device_topology)
    addresses = _slice_addresses(8)
    bindings = [
        binding.get_tpu_worker_binding(
            _one_device_engine_config(data_parallel_size=7, data_parallel_index=k),
            rank=0,
            local_rank=0,
            env={
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": addresses,
                "TPU_LOCAL_RANK_OFFSET": "0",
            },
        )
        for k in range(7)
    ]
    bindings.append(
        binding.get_tpu_worker_binding(
            _one_device_engine_config(data_parallel_size=1, data_parallel_index=0),
            rank=0,
            local_rank=0,
            env={
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": addresses,
                "TPU_LOCAL_RANK_OFFSET": "7",
            },
        )
    )

    assert all(b.host_slice for b in bindings)
    assert [b.rank for b in bindings] == list(range(8))
    assert [b.local_rank for b in bindings] == list(range(8))
    assert {b.world_size for b in bindings} == {8}
    assert {b.init_world_size for b in bindings} == {1}


def test_single_engine_without_a_shared_slice_keeps_the_default_binding(monkeypatch):
    """One TP=1 engine alone needs no slice, whatever the TPU generation."""
    _one_device_topology(monkeypatch, available=False)
    pc = _one_device_engine_config(data_parallel_size=1, data_parallel_index=0)

    b = binding.get_tpu_worker_binding(pc, rank=0, local_rank=0, env={})

    assert not b.host_slice
    assert b.world_size == 1


def test_expert_parallel_dp_does_not_use_the_host_slice_binding(monkeypatch):
    """EP couples the engines, so they keep the unified EP world."""
    _one_device_topology(monkeypatch, available=False)
    pc = _one_device_engine_config(
        data_parallel_size=8, data_parallel_index=3, data_parallel_rank_local=3
    )
    pc.enable_expert_parallel = True

    b = binding.get_tpu_worker_binding(pc, rank=0, local_rank=0, env={})

    assert not b.host_slice
    assert b.as_env()["RANK"] == "3"
    assert b.init_world_size == 1


def test_host_slice_rejects_a_rank_outside_the_slice(monkeypatch):
    """An offset without the shared address list would bind past the slice."""
    _one_device_topology(monkeypatch, available=False)
    pc = _one_device_engine_config(data_parallel_size=8, data_parallel_index=7)

    with pytest.raises(ValueError, match="TORCH_TPU_SLICEBUILDER_ADDRESSES"):
        binding.get_tpu_worker_binding(
            pc, rank=0, local_rank=0, env={"TPU_LOCAL_RANK_OFFSET": "1"}
        )
