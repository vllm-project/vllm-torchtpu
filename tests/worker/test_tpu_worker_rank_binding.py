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
from jax.experimental.pallas import tpu as pltpu
from vllm.config import ParallelConfig

from vllm_torchtpu import tpu_info
from vllm_torchtpu.distributed.pp_slices import PipelineSlices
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


def _dense_dp_chips(dp_size, tp_size):
    """The chip each (replica, TP rank) of a dense DP deployment names."""
    chips = []
    for dp_rank in range(dp_size):
        pc = _parallel_config(
            world_size=tp_size,
            data_parallel_size=dp_size,
            data_parallel_index=dp_rank,
            enable_expert_parallel=False,
            prefill_context_parallel_size=1,
        )
        chips.append(
            [
                binding.get_tpu_worker_binding(
                    pc, rank=tp_rank, local_rank=tp_rank, env={}
                ).chip
                for tp_rank in range(tp_size)
            ]
        )
    return chips


def test_dense_dp_replicas_on_a_v6e_host_take_their_chips_in_pci_order(monkeypatch):
    """DP2 x TP4 on the 8-chip v6e host: each replica names a 4-chip slice, so
    it takes a tray's chips in PCI address order, as a single TP4 engine does."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)

    assert _dense_dp_chips(dp_size=2, tp_size=4) == [[2, 1, 3, 0], [7, 5, 6, 4]]


def test_dense_dp_replicas_of_one_chip_take_their_chips_in_pci_order(monkeypatch):
    """DP2 x TP1 on the 8-chip v6e host: the replicas sit at positions 0 and 1
    of the host, and take the chips there in PCI address order as every other
    slice smaller than the host does."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)

    assert _dense_dp_chips(dp_size=2, tp_size=1) == [[2], [1]]


def test_a_dense_dp_pair_and_a_server_at_an_offset_share_no_chip(monkeypatch):
    """A chip order seen on a ct6e-standard-8t (2x4) pod: TP4 at
    TPU_LOCAL_RANK_OFFSET=4 takes chips 4, 5, 0 and 7, so dense DP2 x TP1 at
    positions 0 and 1 must not take chip 0 by its index."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 6, 4, 5, 0, 7)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    pc = _parallel_config(
        world_size=4,
        local_world_size=4,
        prefill_context_parallel_size=1,
        data_parallel_size=1,
    )

    tp4 = [
        binding.get_tpu_worker_binding(
            pc, rank=rank, local_rank=rank, env={"TPU_LOCAL_RANK_OFFSET": "4"}
        ).chip
        for rank in range(4)
    ]
    dense_dp = [chip for replica in _dense_dp_chips(2, 1) for chip in replica]

    assert tp4 == [4, 5, 0, 7]
    assert dense_dp == [2, 1]
    assert not set(tp4) & set(dense_dp)


def test_dense_dp_replicas_elsewhere_name_their_native_chip(monkeypatch):
    monkeypatch.setattr(tpu_info, "get_ordered_chip_ids", lambda: None)

    assert _dense_dp_chips(dp_size=2, tp_size=4) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def _single_engine(tp_size):
    return _parallel_config(
        world_size=tp_size,
        local_world_size=tp_size,
        prefill_context_parallel_size=1,
        data_parallel_size=1,
    )


@pytest.mark.parametrize("name", ["TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES"])
def test_a_one_rank_engine_keeps_the_chip_its_environment_names(monkeypatch, name):
    """Two TP1 servers a user started on chips 5 and 6 of the 8-chip v6e host:
    the binding names no chip for either, so neither moves to the chip at
    position 0 of the PCI address order, where the two would meet."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 6, 4, 5, 0, 7)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)

    for started_on in ("5", "6"):
        b = binding.get_tpu_worker_binding(
            _single_engine(1), rank=0, local_rank=0, env={name: started_on}
        )
        assert b.chip is None
        assert b.chip_inherited

    # Unset, or set to nothing: the engine takes the chip at its position.
    for env in ({}, {name: ""}):
        b = binding.get_tpu_worker_binding(
            _single_engine(1), rank=0, local_rank=0, env=env
        )
        assert b.chip == 2
        assert not b.chip_inherited


def test_an_engine_of_several_ranks_resolves_the_chip_its_environment_names(
    monkeypatch,
):
    """A spawned worker's environment holds the chip the spawn wrapper named
    for it, which is no chip the server was started on: the binding resolves
    each rank's chip in PCI address order as before."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 6, 4, 5, 0, 7)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)

    bindings = [
        binding.get_tpu_worker_binding(
            _single_engine(4),
            rank=rank,
            local_rank=rank,
            env={"TPU_VISIBLE_CHIPS": "5", "TPU_VISIBLE_DEVICES": "5"},
        )
        for rank in range(4)
    ]

    assert [b.chip for b in bindings] == [2, 1, 3, 6]
    assert not any(b.chip_inherited for b in bindings)


def _ep_dp_chips(dp_size, tp_size, env=None):
    """The chip each (replica, TP rank) of an expert-parallel DP deployment on
    one host names."""
    chips = []
    for dp_rank in range(dp_size):
        pc = _parallel_config(
            world_size=tp_size,
            data_parallel_size=dp_size,
            data_parallel_size_local=dp_size,
            data_parallel_index=dp_rank,
            data_parallel_rank_local=dp_rank,
            enable_expert_parallel=True,
            prefill_context_parallel_size=1,
        )
        chips.append(
            [
                binding.get_tpu_worker_binding(
                    pc, rank=tp_rank, local_rank=tp_rank, env=env or {}
                ).chip
                for tp_rank in range(tp_size)
            ]
        )
    return chips


def test_ep_dp_replicas_on_part_of_a_v6e_host_take_their_chips_in_pci_order(
    monkeypatch,
):
    """DP2 x TP2 with EP on the 8-chip v6e host: the replicas run one 4-chip
    slice, which takes a tray's chips in PCI address order as a single TP4
    engine does."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)

    assert _ep_dp_chips(dp_size=2, tp_size=2) == [[2, 1], [3, 0]]


def test_ep_dp_replicas_on_a_whole_v6e_host_name_no_chip(monkeypatch):
    """DP4 x TP2 with EP uses the host's eight chips, bound by LOCAL_RANK."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)

    assert _ep_dp_chips(dp_size=4, tp_size=2) == [[None, None]] * 4


def test_ep_dp_replicas_elsewhere_name_no_chip(monkeypatch):
    monkeypatch.setattr(tpu_info, "get_ordered_chip_ids", lambda: None)

    assert _ep_dp_chips(dp_size=2, tp_size=2) == [[None, None]] * 2


def test_a_collapsed_ep_dp_config_on_a_whole_v6e_host_names_no_chip(monkeypatch):
    """A model with no MoE layers served with EP as DP2 x TP4: vLLM collapses
    each engine's config to data_parallel_size 1, which no longer says the
    host runs two replicas. TORCH_TPU_DP_SIZE still does, so the slice is
    counted as the host's eight chips and its chips are not reordered."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    pc = _parallel_config(
        world_size=4,
        data_parallel_size=1,
        data_parallel_size_local=1,
        data_parallel_index=1,
        data_parallel_rank_local=1,
        enable_expert_parallel=True,
        prefill_context_parallel_size=1,
    )

    b = binding.get_tpu_worker_binding(
        pc, rank=2, local_rank=2, env={"TORCH_TPU_DP_SIZE": "2"}
    )

    assert b.local_rank == 6
    assert b.chip is None


def test_an_executor_assigned_ep_dp_binding_names_no_chip(monkeypatch):
    """The executor placed the worker (TORCH_TPU_SLICE_*), so its chip is left
    to the LOCAL_RANK it was given."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    env = binding.slice_binding_env(
        rank=3, local_rank=1, world_size=4, local_world_size=2
    )
    pc = _parallel_config(
        world_size=2,
        data_parallel_size=2,
        data_parallel_index=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
    )

    assert (
        binding.get_tpu_worker_binding(pc, rank=1, local_rank=1, env=env).chip is None
    )


def test_a_pcp_engine_and_ep_dp_replicas_at_an_offset_share_no_chip(monkeypatch):
    """A chip order seen on a ct6e-standard-8t (2x4) pod: PCP4 at positions
    0..3 takes chips 2, 1, 3 and 6, so EP DP4 x TP1 at TPU_LOCAL_RANK_OFFSET=4
    must not take chip 6 by its index."""
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 6, 4, 5, 0, 7)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    pcp4_config = _parallel_config(
        world_size=4,
        local_world_size=4,
        prefill_context_parallel_size=4,
        data_parallel_size=1,
    )

    pcp4 = [
        binding.get_tpu_worker_binding(
            pcp4_config, rank=rank, local_rank=rank, env={}
        ).chip
        for rank in range(4)
    ]
    ep_dp = [
        chip
        for replica in _ep_dp_chips(4, 1, env={"TPU_LOCAL_RANK_OFFSET": "4"})
        for chip in replica
    ]

    assert pcp4 == [2, 1, 3, 6]
    assert ep_dp == [4, 5, 0, 7]
    assert not set(pcp4) & set(ep_dp)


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


def test_slice_local_world_size_prefers_ray_executor_env_for_dense_dp():
    """Multi-host Ray dense DP workers inherit the driver's data_parallel_size_local.

    Reading TORCH_TPU_SLICE_LOCAL_WORLD_SIZE first ensures a 1-chip host reports
    slice_local_world_size=1 instead of the cluster-wide DP count.
    """
    pc = _parallel_config(
        world_size=1,
        local_world_size=1,
        data_parallel_size=2,
        data_parallel_size_local=2,
        data_parallel_index=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    env = {
        "TORCH_TPU_DP_SIZE": "2",
        "LOCAL_WORLD_SIZE": "1",
        **binding.slice_binding_env(
            rank=1, local_rank=0, world_size=2, local_world_size=1
        ),
    }
    b = binding.get_tpu_worker_binding(pc, rank=0, local_rank=0, env=env)
    assert b.slice_local_world_size == 1
    assert b.local_world_size == 1

    # Multi-chip host on Ray dense DP reports the host's chip count (4).
    env_4chip = {
        "TORCH_TPU_DP_SIZE": "8",
        "LOCAL_WORLD_SIZE": "4",
        **binding.slice_binding_env(
            rank=5, local_rank=1, world_size=8, local_world_size=4
        ),
    }
    pc_8 = _parallel_config(
        world_size=1,
        local_world_size=1,
        data_parallel_size=8,
        data_parallel_size_local=8,
        data_parallel_index=5,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    b4 = binding.get_tpu_worker_binding(pc_8, rank=0, local_rank=0, env=env_4chip)
    assert b4.slice_local_world_size == 4


def test_slice_local_world_size_dense_dp_mp_and_collapsed_paths():
    # Uncollapsed single-host dense DP (dp_local=8, world=1).
    pc_single = _parallel_config(
        world_size=1,
        local_world_size=1,
        data_parallel_size=8,
        data_parallel_size_local=8,
        data_parallel_index=2,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    assert (
        binding.get_tpu_worker_binding(
            pc_single, rank=0, local_rank=0, env={}
        ).slice_local_world_size
        == 8
    )

    # Collapsed by run_engine_core (data_parallel_size=1) on multi-host mp:
    # count entries matching this replica's host in TORCH_TPU_SLICEBUILDER_ADDRESSES.
    pc_collapsed = _parallel_config(
        world_size=1,
        local_world_size=1,
        data_parallel_size=1,
        data_parallel_size_local=1,
        data_parallel_index=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    env_two_hosts = {
        "TORCH_TPU_DP_SIZE": "2",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": "host0:8070,host1:8070",
    }
    assert (
        binding.get_tpu_worker_binding(
            pc_collapsed, rank=0, local_rank=0, env=env_two_hosts
        ).slice_local_world_size
        == 1
    )

    env_one_host = {
        "TORCH_TPU_DP_SIZE": "4",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": (
            "host0:8070,host0:8071,host0:8072,host0:8073"
        ),
    }
    assert (
        binding.get_tpu_worker_binding(
            pc_collapsed, rank=0, local_rank=0, env=env_one_host
        ).slice_local_world_size
        == 4
    )


@pytest.mark.parametrize(
    ("rank", "local_rank", "slice_rank"),
    [(0, 0, 0), (7, 7, 7), (8, 0, 0), (15, 7, 7)],
)
def test_a_sliced_pipeline_binds_each_worker_into_its_slices_world(
    rank, local_rank, slice_rank
):
    """PP16 of one device a stage over two slices of one host each: every
    slice is a torch.distributed world of eight ranks from 0, and the chip
    a worker opens is unchanged."""
    layout = PipelineSlices(ranks=(8, 8), stages=16, nnodes=2)
    config = _parallel_config(
        pipeline_parallel_size=16,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        world_size=16,
        nnodes=2,
        local_world_size=8,
    )
    b = binding.get_tpu_worker_binding(
        config, rank=rank, local_rank=local_rank, env={}, layout=layout
    )

    assert (b.rank, b.world_size) == (slice_rank, 8)
    assert (b.init_rank, b.init_world_size) == (slice_rank, 8)
    assert (b.init_local_rank, b.native_local_rank) == (local_rank, local_rank)
    assert b.as_env() == {
        "RANK": str(slice_rank),
        "LOCAL_RANK": str(local_rank),
        "WORLD_SIZE": "8",
        "LOCAL_WORLD_SIZE": "8",
    }


def test_a_sliced_pipeline_of_pcp_stages_rebases_the_spawned_worker():
    """PP4 x PCP4 over two slices of one host each: engine rank 12 is rank 4
    of slice 1."""
    layout = PipelineSlices(ranks=(8, 8), stages=4, nnodes=2)
    config = _parallel_config(
        pipeline_parallel_size=4,
        tensor_parallel_size=1,
        prefill_context_parallel_size=4,
        world_size=16,
        nnodes=2,
        local_world_size=8,
    )
    b = binding.get_tpu_worker_binding(
        config,
        rank=12,
        local_rank=4,
        env={"LOCAL_RANK": "4"},
        use_spawned_pcp_local_rank=True,
        layout=layout,
    )

    assert (b.rank, b.world_size, b.init_rank, b.init_world_size) == (4, 8, 4, 8)
    assert (b.local_rank, b.init_local_rank) == (4, 4)


def test_one_slice_keeps_engine_ranks():
    config = _parallel_config(
        pipeline_parallel_size=16,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        world_size=16,
        nnodes=2,
        local_world_size=8,
    )
    b = binding.get_tpu_worker_binding(config, rank=12, local_rank=4, env={})
    assert (b.rank, b.world_size, b.init_rank, b.init_world_size) == (12, 16, 12, 16)


@pytest.mark.parametrize(
    ("rank", "local_rank", "slice_rank", "slice_world"),
    [(0, 0, 0, 8), (7, 3, 7, 8), (8, 0, 0, 4), (11, 3, 3, 4)],
)
def test_a_rank_of_a_smaller_slice_binds_into_its_slices_world(
    rank, local_rank, slice_rank, slice_world
):
    """PP12 of one device a stage on three hosts of four, as stages (8, 4):
    slice 0 on two hosts, slice 1 on one."""
    layout = PipelineSlices(ranks=(8, 4), stages=12, nnodes=3)
    config = _parallel_config(
        pipeline_parallel_size=12,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        world_size=12,
        nnodes=3,
        local_world_size=4,
    )
    b = binding.get_tpu_worker_binding(
        config, rank=rank, local_rank=local_rank, env={}, layout=layout
    )

    assert (b.rank, b.world_size) == (slice_rank, slice_world)
    assert (b.init_rank, b.init_world_size) == (slice_rank, slice_world)
    assert (b.local_rank, b.local_world_size) == (local_rank, 4)


def test_external_launcher_preserves_dp_global_rank_and_world(monkeypatch):
    """ExternalLauncher passes DP-global rank/world without re-multiplying."""
    pc = _parallel_config(
        world_size=8,
        prefill_context_parallel_size=1,
        data_parallel_size=2,
        data_parallel_index=1,
        enable_expert_parallel=True,
        distributed_executor_backend="external_launcher",
    )
    b = binding.get_tpu_worker_binding(
        pc, rank=4, local_rank=4, env={"LOCAL_WORLD_SIZE": "8"}
    )
    assert b.rank == 4
    assert b.local_rank == 4
    assert b.world_size == 8
    assert b.init_rank == 4
    assert b.init_world_size == 8
    assert b.dp_rank == 1
    assert b.dp_size == 2
    assert b.chip is None
    assert not b.chip_inherited

    # Multi-host cohort: LOCAL_WORLD_SIZE < world_size with rank != local_rank.
    pc_multihost = _parallel_config(
        world_size=16,
        prefill_context_parallel_size=1,
        data_parallel_size=4,
        data_parallel_index=3,
        enable_expert_parallel=True,
        distributed_executor_backend="external_launcher",
    )
    b_mh = binding.get_tpu_worker_binding(
        pc_multihost, rank=12, local_rank=4, env={"LOCAL_WORLD_SIZE": "8"}
    )
    assert b_mh.rank == 12
    assert b_mh.local_rank == 4
    assert b_mh.world_size == 16
    assert b_mh.local_world_size == 8
    assert b_mh.init_rank == 12
    assert b_mh.init_world_size == 16
    assert b_mh.dp_rank == 3
    assert b_mh.dp_size == 4
    assert b_mh.chip is None
    with pytest.raises(ValueError, match="local_rank=8.*local_world=8"):
        binding.get_tpu_worker_binding(
            pc_multihost, rank=12, local_rank=8, env={"LOCAL_WORLD_SIZE": "8"}
        )

    # Unset LOCAL_WORLD_SIZE falls back to world_size // nnodes (warns on nnodes=1).
    pc_multihost_nnodes = _parallel_config(
        world_size=16,
        nnodes=2,
        prefill_context_parallel_size=1,
        data_parallel_size=4,
        data_parallel_index=3,
        enable_expert_parallel=True,
        distributed_executor_backend="external_launcher",
    )
    b_env_unset_mh = binding.get_tpu_worker_binding(
        pc_multihost_nnodes, rank=12, local_rank=4, env={}
    )
    assert b_env_unset_mh.local_world_size == 8

    warnings: list[tuple[str, tuple]] = []
    monkeypatch.setattr(
        binding.logger,
        "warning_once",
        lambda msg, *args: warnings.append((msg, args)),
    )
    b_env_unset_single = binding.get_tpu_worker_binding(
        pc, rank=4, local_rank=4, env={}
    )
    assert b_env_unset_single.local_world_size == 8
    assert len(warnings) == 1
    assert "LOCAL_WORLD_SIZE" in warnings[0][0]

    # Out-of-bounds rank is rejected with diagnostic details.
    with pytest.raises(ValueError, match="rank=8.*world_size=8"):
        binding.get_tpu_worker_binding(
            pc, rank=8, local_rank=0, env={"LOCAL_WORLD_SIZE": "8"}
        )

    # Falls back to data_parallel_rank when data_parallel_index is None.
    pc_no_index = _parallel_config(
        world_size=8,
        prefill_context_parallel_size=1,
        data_parallel_size=2,
        data_parallel_index=None,
        data_parallel_rank=1,
        enable_expert_parallel=True,
        distributed_executor_backend="external_launcher",
    )
    b_fallback = binding.get_tpu_worker_binding(
        pc_no_index, rank=4, local_rank=4, env={"LOCAL_WORLD_SIZE": "8"}
    )
    assert b_fallback.dp_rank == 1

    # Multi-slice pp_slices layout is rejected under external_launcher.
    layout = PipelineSlices(ranks=(4, 4), stages=8, nnodes=2)
    with pytest.raises(NotImplementedError, match="pp_slices"):
        binding.get_tpu_worker_binding(
            pc,
            rank=4,
            local_rank=4,
            env={"LOCAL_WORLD_SIZE": "8"},
            layout=layout,
        )
