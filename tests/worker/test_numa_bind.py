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
"""Tests for the per-worker NUMA bind: it narrows the inherited CPU set to the
chip's node and never widens it."""

import ctypes
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_torchtpu.worker import cpu_pinning, numa_bind, worker_options

_NODE1_CPUS = "56-111,168-223"


def _bind(inherited, node=1, node_cpulist=_NODE1_CPUS, cdll=None):
    """Bind on a one-chip host whose chip sits on `node`; returns the CPU sets
    applied. `cdll` stands in for ctypes.CDLL (by default libnuma is missing)."""
    applied = []

    def fake_read(path):
        assert path == f"/sys/devices/system/node/node{node}/cpulist"
        return node_cpulist

    with (
        patch.object(numa_bind, "tpu_pci_devices", return_value=["0000:c0"]),
        patch.object(numa_bind, "pci_numa_node", return_value=node),
        # The node's CPUs come from tpu_cpu_pinning's lookup.
        patch.object(cpu_pinning, "_read", side_effect=fake_read),
        patch("os.sched_getaffinity", return_value=set(inherited)),
        patch("os.sched_setaffinity", side_effect=lambda _, c: applied.append(c)),
        patch("ctypes.CDLL", side_effect=cdll or OSError("no libnuma")),
    ):
        numa_bind.bind_to_chip_numa_node(0, 1)
    return applied


def _libnuma(available=0):
    """A stand-in for ctypes.CDLL that opens a libnuma whose
    numa_available() returns `available`; records the library names opened
    and the libnuma calls with their arguments."""
    opened, calls = [], []

    def numa_available():
        calls.append(("numa_available",))
        return available

    def numa_set_preferred(node):
        calls.append(("numa_set_preferred", type(node), node.value))

    lib = SimpleNamespace(
        numa_available=numa_available, numa_set_preferred=numa_set_preferred
    )

    def cdll(name):
        opened.append(name)
        return lib

    return cdll, opened, calls


_NODE1_SET = set(range(56, 112)) | set(range(168, 224))


def test_unrestricted_worker_gets_the_whole_node():
    applied = _bind(inherited=range(224))
    assert applied == [_NODE1_SET]


def test_launcher_reservation_is_kept_by_intersection():
    inherited = set(range(224)) - set(range(8)) - set(range(56, 64))
    applied = _bind(inherited=inherited)
    assert applied == [set(range(64, 112)) | set(range(168, 224))]


def test_no_cpu_on_the_node_leaves_the_inherited_set():
    assert _bind(inherited=range(56)) == []


@pytest.mark.parametrize(
    "inherited", [range(224), range(56)], ids=["cpus-on-node", "no-cpu-on-node"]
)
def test_libnuma_prefers_the_chips_node_after_checking_numa_support(inherited):
    """libnuma's rule: numa_available() comes first. Then the chip's node
    becomes the preferred memory node, also when the CPU set stays as
    inherited."""
    cdll, opened, calls = _libnuma()
    with patch.object(numa_bind, "logger") as log:
        _bind(inherited=inherited, cdll=cdll)
    assert opened == ["libnuma.so.1"]
    assert calls == [("numa_available",), ("numa_set_preferred", ctypes.c_int, 1)]
    assert log.info.call_args_list[-1].args[-1] == "memory preferred there"
    log.warning.assert_not_called()


def test_without_libnuma_the_cpu_set_still_narrows():
    with patch.object(numa_bind, "logger") as log:
        applied = _bind(inherited=range(224))
    assert applied == [_NODE1_SET]
    assert log.info.call_args_list[-1].args[-1] == (
        "memory policy unchanged (libnuma unavailable)"
    )
    log.warning.assert_not_called()


def test_without_numa_support_the_memory_policy_is_left_alone():
    """numa_available() returns -1: no other libnuma call is made, and the CPU
    set still narrows."""
    cdll, _, calls = _libnuma(available=-1)
    with patch.object(numa_bind, "logger") as log:
        applied = _bind(inherited=range(224), cdll=cdll)
    assert applied == [_NODE1_SET]
    assert calls == [("numa_available",)]
    assert log.info.call_args_list[-1].args[-1] == (
        "memory policy unchanged (libnuma reports no NUMA support)"
    )
    log.warning.assert_not_called()


@pytest.mark.parametrize(
    "cpulist", [OSError("no such node"), "56-x"], ids=["unreadable", "malformed"]
)
def test_node_cpus_that_cannot_be_read_leave_placement_unchanged(cpulist):
    """tpu_cpu_pinning's node lookup raises OSError for a missing file and
    ValueError for text it cannot parse; either way the bind warns and leaves
    both the CPU set and the memory policy as they were."""
    cdll, opened, _ = _libnuma()
    with (
        patch.object(numa_bind, "tpu_pci_devices", return_value=["0000:c0"]),
        patch.object(numa_bind, "pci_numa_node", return_value=1),
        patch.object(cpu_pinning, "_read", side_effect=[cpulist]),
        patch("os.sched_getaffinity", return_value=set(range(224))),
        patch("os.sched_setaffinity") as setaffinity,
        patch("ctypes.CDLL", side_effect=cdll),
        patch.object(numa_bind, "logger") as log,
    ):
        numa_bind.bind_to_chip_numa_node(0, 1)
    setaffinity.assert_not_called()
    assert opened == []
    log.warning.assert_called_once()


def test_chip_without_numa_node_is_left_alone():
    """The bind stops at the missing node: it reads no node's CPUs, warns
    about nothing, and leaves the CPU set and the memory policy alone."""
    cdll, opened, _ = _libnuma()
    with (
        patch.object(numa_bind, "tpu_pci_devices", return_value=["0000:c0"]),
        patch.object(numa_bind, "pci_numa_node", return_value=None),
        patch.object(numa_bind, "node_cpus") as node_cpus,
        patch("os.sched_setaffinity") as setaffinity,
        patch("ctypes.CDLL", side_effect=cdll),
        patch.object(numa_bind, "logger") as log,
    ):
        numa_bind.bind_to_chip_numa_node(0, 1)
    node_cpus.assert_not_called()
    setaffinity.assert_not_called()
    assert opened == []
    log.warning.assert_not_called()
    log.info.assert_called_once()
    assert "has no NUMA node" in log.info.call_args.args[0]


@pytest.mark.parametrize(
    "local_ranks, num_chips, expected",
    [
        (8, 4, [0, 0, 1, 1, 2, 2, 3, 3]),  # two ranks per TPU PCI function
        (8, 8, list(range(8))),  # tpu7x: one PCI function per device
        (4, 4, [0, 1, 2, 3]),
        (1, 1, [0]),
        (6, 4, [None] * 6),  # ranks do not divide over the chips
        (4, 0, [None] * 4),  # no TPU found in sysfs
    ],
)
def test_chip_for_local_rank(local_ranks, num_chips, expected):
    chips = [
        numa_bind.chip_for_local_rank(r, local_ranks, num_chips)
        for r in range(local_ranks)
    ]
    assert chips == expected
    assert numa_bind.chip_for_local_rank(local_ranks, local_ranks, num_chips) is None


def test_rank_past_the_chips_is_left_unbound():
    with (
        patch.object(numa_bind, "tpu_pci_devices", return_value=["a", "b", "c", "d"]),
        patch.object(numa_bind, "pci_numa_node") as node,
        patch("os.sched_setaffinity") as setaffinity,
    ):
        numa_bind.bind_to_chip_numa_node(5, 6)
    node.assert_not_called()
    setaffinity.assert_not_called()


def test_rank_binds_to_its_chips_node():
    with (
        patch.object(numa_bind, "tpu_pci_devices", return_value=["a", "b", "c", "d"]),
        patch.object(numa_bind, "pci_numa_node", return_value=None) as node,
    ):
        numa_bind.bind_to_chip_numa_node(5, 8)
    node.assert_called_once_with("c")


def test_chip_lookup_orders_tpu_functions_by_pci_address(tmp_path):
    def device(addr, vendor, pci_class, node):
        d = tmp_path / addr
        d.mkdir()
        (d / "vendor").write_text(vendor + "\n")
        (d / "class").write_text(pci_class + "\n")
        (d / "numa_node").write_text(f"{node}\n")

    device("0000:c0:00.0", "0x1ae0", "0xff0000", 1)
    device("0000:05:00.0", "0x1ae0", "0xff0000", 0)
    device("0000:06:00.0", "0x1ae0", "0x020000", 0)  # Google NIC, not a TPU
    device("0000:07:00.0", "0x8086", "0xff0000", 0)  # another vendor
    device("0000:d0:00.0", "0x1ae0", "0xff0000", -1)  # no NUMA node
    with patch.object(numa_bind, "_PCI_DEVICES", str(tmp_path)):
        assert numa_bind.tpu_pci_devices() == [
            "0000:05:00.0",
            "0000:c0:00.0",
            "0000:d0:00.0",
        ]
        assert numa_bind.pci_numa_node("0000:05:00.0") == 0
        assert numa_bind.pci_numa_node("0000:c0:00.0") == 1
        assert numa_bind.pci_numa_node("0000:d0:00.0") is None
        assert numa_bind.pci_numa_node("0000:ff:00.0") is None


def _worker(section, *, local_world_size=4, dp_local=None):
    additional = {} if section is None else {"tpu_worker": section}
    return SimpleNamespace(
        vllm_config=SimpleNamespace(additional_config=additional),
        parallel_config=SimpleNamespace(
            local_world_size=local_world_size, data_parallel_size_local=dp_local
        ),
    )


@pytest.mark.parametrize("section", [None, {}, {"numa_bind": False}])
def test_bind_is_off_by_default(section):
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    with patch("vllm_torchtpu.worker.tpu_worker.bind_to_chip_numa_node") as bind:
        TPUWorker._maybe_bind_numa(_worker(section), 3, dp_size=1)
    bind.assert_not_called()


@pytest.mark.parametrize(
    "dp_size, dp_local, expected_ranks",
    [
        (1, None, 4),  # one engine: its local ranks
        (2, 2, 8),  # two host-local DP engines share the host's chips
        # DP4 over two hosts: this host runs two of the four DP engines.
        (4, 2, 8),
        (4, None, 16),  # DP size stands in for an unset local DP size
    ],
)
def test_bind_counts_the_hosts_workers(dp_size, dp_local, expected_ranks):
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    worker = _worker({"numa_bind": True}, dp_local=dp_local)
    with patch("vllm_torchtpu.worker.tpu_worker.bind_to_chip_numa_node") as bind:
        TPUWorker._maybe_bind_numa(worker, 3, dp_size=dp_size)
    bind.assert_called_once_with(3, expected_ranks)


_INIT_DEVICE_ENV_KEYS = (
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "DEBUG_TPU_LOCAL_RANK_OFFSET",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "TORCH_TPU_DP_MASTER_ADDR",
    "TORCH_TPU_DP_SIZE",
    "TORCH_TPU_SLICE_LOCAL_RANK",
    "TORCH_TPU_SLICE_LOCAL_WORLD_SIZE",
    "TORCH_TPU_SLICE_RANK",
    "TORCH_TPU_SLICE_WORLD_SIZE",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_TOPOLOGY",
    "TPU_LOCAL_RANK_OFFSET",
    "TPU_MULTIHOST_BACKEND",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
    "TPU_VISIBLE_DEVICE_PATHS",
    "VLLM_TPU_DEVICE_ORDER",
    "WORLD_SIZE",
)


@pytest.mark.parametrize(
    "rank_offset, binds", [(None, True), ("4", False)], ids=["no_offset", "offset_4"]
)
def test_init_device_binds_before_the_distributed_init(monkeypatch, rank_offset, binds):
    """init_device on a worker of the second of four EP DP engines (TP2):
    the bind runs before init_distributed_environment, with this worker's
    native local rank and the host's 8 workers, and the worker keeps the
    binding's DP rank and size. With TPU_LOCAL_RANK_OFFSET=4 the engine's
    ranks run on other devices than their local rank names, so init_device
    hands the binding's offset to the bind, which leaves placement alone."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import torch
    from vllm.config import ParallelConfig

    from vllm_torchtpu.worker.tpu_rank_binding import get_tpu_worker_binding
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    for key in _INIT_DEVICE_ENV_KEYS:
        # Registered first, so that teardown restores each of these keys,
        # including those init_device sets on this path.
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key)
    monkeypatch.setenv("TORCH_TPU_DP_MASTER_PORT", "29600")
    if rank_offset is not None:
        monkeypatch.setenv("TPU_LOCAL_RANK_OFFSET", rank_offset)
    pc = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=4,
        data_parallel_size_local=4,
        enable_expert_parallel=True,
        numa_bind=False,
    )
    pc.data_parallel_index = 1
    expected = get_tpu_worker_binding(
        pc, 0, 0, env=dict(os.environ), use_spawned_pcp_local_rank=True
    )
    host_workers = pc.local_world_size * pc.data_parallel_size_local
    worker = TPUWorker.__new__(TPUWorker)
    worker.vllm_config = MagicMock()
    worker.vllm_config.additional_config = {"tpu_worker": {"numa_bind": True}}
    worker.parallel_config = pc
    worker.rank = 0
    worker.local_rank = 0
    worker.distributed_init_method = "tcp://127.0.0.1:29500"
    worker.devices = [torch.device("cpu")]
    worker.is_driver_worker = True
    worker.model_runner_cls = MagicMock()
    # As TPUWorker.__init__ leaves them.
    worker._dp_rank = 0
    worker._dp_size = 1
    events = []
    with (
        patch(
            "vllm_torchtpu.worker.tpu_worker.bind_to_chip_numa_node",
            side_effect=lambda *args: events.append(("bind", args)),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.init_distributed_environment",
            side_effect=lambda *args, **kwargs: events.append(("init", ())),
        ),
        patch(
            "vllm.platforms.current_platform",
            MagicMock(get_worker_distributed_backend=MagicMock(return_value="gloo")),
        ),
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._get_tpu_topology",
            return_value="1,1,1",
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.set_current_vllm_config",
            side_effect=lambda _: nullcontext(),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.pcp_topology_order",
            side_effect=lambda *_, **__: nullcontext(),
        ),
        patch("vllm_torchtpu.worker.tpu_worker.ensure_model_parallel_initialized"),
        patch(
            "vllm_torchtpu.worker.tpu_worker.get_pp_group",
            return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        ),
        patch("vllm_torchtpu.worker.tpu_worker.TPUModelRunner"),
        patch("vllm_torchtpu.worker.tpu_worker.vllm_utils.report_usage_stats"),
    ):
        worker.init_device()
    bind = [("bind", (expected.native_local_rank, host_workers))] if binds else []
    assert events == [*bind, ("init", ())]
    assert expected.local_rank_offset == (0 if rank_offset is None else 4)
    assert host_workers == 8
    assert (worker._dp_rank, worker._dp_size) == (1, 4)
    assert (worker._dp_rank, worker._dp_size) == (expected.dp_rank, expected.dp_size)


@pytest.mark.parametrize("numa_bind_on, pinned", [(True, []), (False, [(3, 1)])])
def test_warmup_pinning_steps_aside_for_this_bind(monkeypatch, numa_bind_on, pinned):
    """A model directory can turn tpu_cpu_pinning on by default. With
    tpu_worker.numa_bind on, the worker was bound before warmup, so it does
    not pin again after warmup, as under vLLM's --numa-bind."""
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    applied = []
    monkeypatch.setattr(cpu_pinning, "apply", lambda *args: applied.append(args))
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(capture_model=lambda: None),
        compilation_config=SimpleNamespace(compilation_time=0.0),
        speculative_config=None,
        vllm_config=SimpleNamespace(
            additional_config={
                cpu_pinning.KEY: True,
                "tpu_worker": {"numa_bind": numa_bind_on},
            }
        ),
        parallel_config=SimpleNamespace(numa_bind=False),
        rank=3,
        local_rank=1,
    )
    with (
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap"),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
        patch("vllm_torchtpu.worker.tpu_worker.logger") as logger,
    ):
        TPUWorker.compile_or_warm_up_model(worker)
    assert applied == pinned
    skipped = [
        c.args[0] for c in logger.info.call_args_list if "CPU pin skipped" in c.args[0]
    ]
    assert skipped == (
        ["CPU pin skipped: tpu_worker.numa_bind is set"] if numa_bind_on else []
    )


def test_bind_leaves_an_engine_with_a_rank_offset_alone():
    """With TPU_LOCAL_RANK_OFFSET=4 the engine's local ranks 0-3 run on chips
    past the first four, so mapping them as the host's first ranks would bind
    them to the wrong node."""
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    worker = _worker({"numa_bind": True})
    with patch("vllm_torchtpu.worker.tpu_worker.bind_to_chip_numa_node") as bind:
        TPUWorker._maybe_bind_numa(worker, 3, dp_size=1, local_rank_offset=4)
    bind.assert_not_called()


@pytest.mark.parametrize(
    "env",
    [
        # The legacy init path adds it to each worker's local rank.
        {"DEBUG_TPU_LOCAL_RANK_OFFSET": "4"},
        # Worker spawn pins local rank r to device order[r].
        {"VLLM_TPU_DEVICE_ORDER": "0,4,1,5"},
        # The Ray executor runs each worker on the chip Ray assigned it, and
        # vLLM's parallel config counts a two-host TP16 engine's 16 workers
        # as one host's.
        {"TPU_MULTIHOST_BACKEND": "ray"},
    ],
)
def test_bind_leaves_an_engine_with_moved_ranks_alone(monkeypatch, env):
    """TP4 on devices 4-7, in the order 0,4,1,5, or on Ray's chips: mapping
    local ranks 0-3 onto the host's first devices would bind some of them to
    the wrong node."""
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    worker = _worker({"numa_bind": True})
    with (
        patch("vllm_torchtpu.worker.tpu_worker.bind_to_chip_numa_node") as bind,
        patch("vllm_torchtpu.worker.tpu_worker.logger") as logger,
    ):
        TPUWorker._maybe_bind_numa(worker, 3, dp_size=1)
    bind.assert_not_called()
    (call,) = logger.info.call_args_list
    assert call.args[1] == "{}={}".format(*next(iter(env.items())))


@pytest.mark.parametrize(
    "local_ranks, num_devices",
    [
        (4, 8),  # TP4 on half of an 8-device host
        (2, 8),  # a dense-model DP engine: vLLM sets its local DP size to 1
    ],
)
def test_ranks_on_part_of_a_host_are_left_unbound(local_ranks, num_devices):
    """The host's TPU PCI functions are its devices (8 on a tpu7x host), so an
    engine with fewer ranks than devices does not map and is left alone."""
    devices = [f"d{i}" for i in range(num_devices)]
    with (
        patch.object(numa_bind, "tpu_pci_devices", return_value=devices),
        patch.object(numa_bind, "pci_numa_node") as node,
        patch("os.sched_setaffinity") as setaffinity,
    ):
        for rank in range(local_ranks):
            numa_bind.bind_to_chip_numa_node(rank, local_ranks)
    node.assert_not_called()
    setaffinity.assert_not_called()


def _engine_config(numa_bind, vllm_numa_bind):
    return SimpleNamespace(
        additional_config={"tpu_worker": {"numa_bind": numa_bind}},
        parallel_config=SimpleNamespace(numa_bind=vllm_numa_bind),
    )


def test_vllms_numa_bind_and_this_one_are_refused_together():
    with pytest.raises(ValueError, match="--numa-bind"):
        worker_options.check(_engine_config(True, True))
    for numa_bind_on, vllm_on in [(True, False), (False, True), (False, False)]:
        options = worker_options.check(_engine_config(numa_bind_on, vllm_on))
        assert options.numa_bind is numa_bind_on


def test_platform_hook_refuses_both_numa_binds():
    """Before any patch installs and before a worker starts."""
    from vllm.config import ParallelConfig, VllmConfig

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    with (
        patch("vllm_torchtpu.patch_registry.apply") as apply,
        patch.object(TpuPlatform, "_prepare_singlehost_tpu_env"),
        patch.object(TpuPlatform, "uses_host_device_handling", return_value=True),
        pytest.raises(ValueError, match="turn one of them off"),
    ):
        VllmConfig(
            parallel_config=ParallelConfig(numa_bind=True),
            additional_config={"tpu_worker": {"numa_bind": True}},
        )
    apply.assert_not_called()


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"numa_bind": 1}, "must be a bool"),
        ({"numa": True}, "unknown keys"),
        ("on", "must be a JSON object"),
    ],
)
def test_worker_options_are_strict(raw, message):
    with pytest.raises(ValueError, match=message):
        worker_options.parse(raw)


def test_worker_section_is_kept_out_of_the_compile_cache_key():
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert worker_options.SECTION in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
