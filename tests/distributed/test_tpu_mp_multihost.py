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

import os
import socket
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import pytest
from vllm.config import ParallelConfig

from vllm_torchtpu.distributed import pp_slices
from vllm_torchtpu.distributed import tpu_mp_multihost as mp
from vllm_torchtpu.platforms import tpu_platform


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCH_TPU_MP_RENDEZVOUS_PORT",
        "TORCH_TPU_BASE_PORT",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
        "TORCH_TPU_XPROF_SESSION_ID",
        "TPU_NUM_HOSTS",
        "NODE_RANK",
        "LWS_LEADER_ADDRESS",
        "LWS_WORKER_INDEX",
        mp._DONE_SENTINEL,
        mp._DP_DONE_SENTINEL,
    ):
        # Track absent keys too, since the module writes os.environ directly.
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key)
    monkeypatch.setattr(mp, "_keepalive_stores", [])


@pytest.mark.parametrize("override,expected", [(None, 9001), ("9100", 9100)])
def test_rendezvous_port(monkeypatch, override, expected):
    if override is not None:
        monkeypatch.setenv("TORCH_TPU_MP_RENDEZVOUS_PORT", override)
    assert mp._rendezvous_port(9000) == expected


@pytest.mark.parametrize("seconds", [None, 10800])
def test_rendezvous_waits_default_300_s_unless_vllm_sets_a_cpu_timeout(seconds):
    config = ParallelConfig(cpu_distributed_timeout_seconds=seconds)
    expected = timedelta(seconds=300 if seconds is None else seconds)
    assert mp._rendezvous_timeout(config) == expected


@pytest.mark.parametrize(
    "slices", [None, [], [4, 2]], ids=["unset", "one_slice", "agreed"]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_rendezvous_orders_peers_and_shares_session(monkeypatch, rank, slices):
    values = {
        "test_ip_0": b"10.0.0.1",
        "test_ip_1": b"10.0.0.2",
        "test_sb_host_0": b"10.0.0.1",
        "test_sb_host_1": b"10.0.0.2",
    }
    if slices is not None:
        # Every host publishes the same cut.
        published = ",".join(map(str, slices))
        values |= {
            "test_slices_0": published.encode(),
            "test_slices_1": published.encode(),
        }
    values["test_xprof_session_id"] = b"12345"
    store = Mock()
    store.get.side_effect = values.__getitem__
    create_store = Mock(return_value=store)
    monkeypatch.setattr(mp.dist, "TCPStore", create_store)
    monkeypatch.setattr(mp, "get_ip", lambda: f"10.0.0.{rank + 1}")
    monkeypatch.setattr(mp.time, "time_ns", lambda: 12345)
    assert mp._rendezvous_hosts(
        num_peers=2,
        peer_index=rank,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="test",
        timeout=timedelta(seconds=77),
        slices=slices,
    ) == (["10.0.0.1", "10.0.0.2"], ["10.0.0.1", "10.0.0.2"], "12345")
    create_store.assert_called_once_with(
        host_name="10.0.0.1",
        port=9001,
        world_size=2,
        is_master=rank == 0,
        timeout=timedelta(seconds=77),
    )
    expected_sets = [
        call(f"test_ip_{rank}", f"10.0.0.{rank + 1}"),
        call(f"test_sb_host_{rank}", f"10.0.0.{rank + 1}"),
    ]
    if slices is not None:
        expected_sets.append(call(f"test_slices_{rank}", ",".join(map(str, slices))))
    if rank == 0:
        expected_sets.append(call("test_xprof_session_id", "12345"))
    assert store.set.call_args_list == expected_sets
    store.wait.assert_called_once_with(list(values), timedelta(seconds=77))
    assert mp._keepalive_stores == ([store] if rank == 0 else [])


def test_rendezvous_rejects_duplicate_slicebuilder_hosts(monkeypatch):
    values = {
        "test_ip_0": b"2001:db8::1",
        "test_ip_1": b"2001:db8::2",
        "test_sb_host_0": b"shared-host.internal",
        "test_sb_host_1": b"shared-host.internal",
        "test_xprof_session_id": b"12345",
    }
    store = Mock()
    store.get.side_effect = values.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: "2001:db8::1")
    monkeypatch.setattr(
        mp, "resolve_local_slicebuilder_host", lambda _ip: "shared-host.internal"
    )
    with pytest.raises(ValueError, match="same slicebuilder host"):
        mp._rendezvous_hosts(
            num_peers=2,
            peer_index=0,
            master_addr="2001:db8::1",
            port=9001,
            key_prefix="test",
            timeout=mp._RENDEZVOUS_TIMEOUT,
        )


@pytest.fixture
def bootstrap(monkeypatch):
    rendezvous = Mock(
        return_value=(["10.0.0.1", "10.0.0.2"], ["10.0.0.1", "10.0.0.2"], "session")
    )
    topology = Mock(return_value="1,2,2,2")
    monkeypatch.setattr(mp, "_rendezvous_hosts", rendezvous)
    monkeypatch.setattr(tpu_platform, "get_tpu_multihost_topology", topology)
    return rendezvous, topology


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("base_port", [None, "8500"])
@pytest.mark.parametrize(
    "cpu_timeout, rendezvous_timeout",
    [(None, timedelta(seconds=300)), (timedelta(hours=3), timedelta(hours=3))],
    ids=["default", "cpu-timeout"],
)
def test_mp_bootstrap_and_reentry(
    monkeypatch, bootstrap, rank, base_port, cpu_timeout, rendezvous_timeout
):
    rendezvous, topology = bootstrap
    if base_port is not None:
        monkeypatch.setenv("TORCH_TPU_BASE_PORT", base_port)
    config = SimpleNamespace(
        nnodes=2,
        node_rank=rank,
        local_world_size=4,
        master_addr="10.0.0.1",
        master_port=9000,
        cpu_distributed_timeout=cpu_timeout,
    )
    mp.prepare_mp_multihost_env(config)
    rendezvous.assert_called_once_with(
        num_peers=2,
        peer_index=rank,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="tpu_mp_nnodes",
        timeout=rendezvous_timeout,
        slices=[],
        preset_sb="",
    )
    topology.assert_called_once_with(8)
    ports = "8500,8501,8502,8503" if base_port else "8070,8071,8072,8073"
    expected_addresses = [
        f"{ip}:{port}" for ip in ["10.0.0.1", "10.0.0.2"] for port in ports.split(",")
    ]
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
        expected_addresses
    )
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "1,2,2,2"
    assert os.environ["TPU_NUM_HOSTS"] == "2"
    assert os.environ["NODE_RANK"] == str(rank)
    assert os.environ["TORCH_TPU_XPROF_SESSION_ID"] == "session"
    assert os.environ["MASTER_ADDR"] == config.master_addr
    assert os.environ["MASTER_PORT"] == str(config.master_port)
    mp.prepare_mp_multihost_env(config)
    assert rendezvous.call_count == 1
    assert os.environ["MASTER_PORT"] == str(config.master_port)


def test_single_host_skips_rendezvous(bootstrap):
    mp.prepare_mp_multihost_env(SimpleNamespace(nnodes=1))
    bootstrap[0].assert_not_called()
    bootstrap[1].assert_not_called()
    assert mp._DONE_SENTINEL not in os.environ


@pytest.mark.parametrize("local_size", [0, -1, 4, 8])
def test_dp_without_remote_replicas_skips_rendezvous(bootstrap, local_size):
    config = SimpleNamespace(data_parallel_size=4, data_parallel_size_local=local_size)
    assert not mp.prepare_mp_multihost_dp_env(config, 8)
    bootstrap[0].assert_not_called()


def test_dp_rejects_uneven_host_partition(bootstrap):
    config = SimpleNamespace(data_parallel_size=5, data_parallel_size_local=2)
    with pytest.raises(ValueError, match="must be a multiple"):
        mp.prepare_mp_multihost_dp_env(config, 10)
    bootstrap[0].assert_not_called()


@pytest.mark.parametrize("start_rank,peer", [(0, 0), (2, 1)])
def test_dp_bootstrap_sets_slice_and_reapplies_master_ports(
    bootstrap, start_rank, peer
):
    rendezvous, topology = bootstrap
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=start_rank,
        data_parallel_rpc_port=9000,
        data_parallel_master_ip="10.0.0.1",
        world_size=2,
        local_world_size=2,
        cpu_distributed_timeout=timedelta(seconds=10800),
    )
    assert mp.prepare_mp_multihost_dp_env(config, 8)
    rendezvous.assert_called_once_with(
        num_peers=2,
        peer_index=peer,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="tpu_mp_dp",
        timeout=timedelta(seconds=10800),
        check_host_ips=ANY,
        preset_sb="",
    )
    topology.assert_called_once_with(8)
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == (
        "10.0.0.1:8070,10.0.0.1:8071,10.0.0.1:8072,10.0.0.1:8073,"
        "10.0.0.2:8070,10.0.0.2:8071,10.0.0.2:8072,10.0.0.2:8073"
    )
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "1,2,2,2"
    assert os.environ["TORCH_TPU_XPROF_SESSION_ID"] == "session"
    assert config._data_parallel_master_port_list == [9100, 9101, 9102, 9103, 9104]
    config._data_parallel_master_port_list = [42]
    assert mp.prepare_mp_multihost_dp_env(config, 8)
    assert config._data_parallel_master_port_list == [9100, 9101, 9102, 9103, 9104]
    assert rendezvous.call_count == 1


def test_failed_bootstrap_can_retry(bootstrap):
    rendezvous, topology = bootstrap
    rendezvous.side_effect = RuntimeError("peer timeout")
    config = SimpleNamespace(
        nnodes=2,
        node_rank=0,
        local_world_size=4,
        master_addr="10.0.0.1",
        master_port=9000,
        cpu_distributed_timeout=None,
    )
    with pytest.raises(RuntimeError, match="peer timeout"):
        mp.prepare_mp_multihost_env(config)
    assert mp._DONE_SENTINEL not in os.environ
    topology.assert_not_called()
    rendezvous.side_effect = None
    mp.prepare_mp_multihost_env(config)
    assert os.environ[mp._DONE_SENTINEL] == "2"


def test_dp_master_port_list_is_derived_from_the_rpc_port():
    ports = mp.dp_master_port_list(29550)
    assert ports == [29650, 29651, 29652, 29653, 29654]
    # vLLM pops ports off the list it holds; the next caller still gets five.
    ports.pop()
    assert mp.dp_master_port_list(29550) == [29650, 29651, 29652, 29653, 29654]


def test_dp_bootstrap_takes_the_ports_from_the_helper(monkeypatch, bootstrap):
    """The multi-port DP child calls the same helper (test_tpu_multiport_dp.py)."""
    monkeypatch.setattr(mp, "dp_master_port_list", lambda rpc_port: [rpc_port, -1])
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_rpc_port=9000,
        data_parallel_master_ip="10.0.0.1",
        world_size=2,
        local_world_size=2,
        cpu_distributed_timeout=None,
    )
    assert mp.prepare_mp_multihost_dp_env(config, 8)
    assert config._data_parallel_master_port_list == [9000, -1]


@pytest.mark.parametrize(
    "host_ips,repeated",
    [
        # The four ranks of a multi-port DP server with the option off: four
        # one-rank slices, all on this host.
        (["10.0.0.1"] * 4, "['10.0.0.1']"),
        (["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.3"], "['10.0.0.1']"),
        # A repeat that does not involve the first host.
        (["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.2"], "['10.0.0.2']"),
    ],
)
def test_dp_refuses_two_slices_on_one_host(monkeypatch, host_ips, repeated):
    """Through the real rendezvous: an IPv4 peer publishes its IP as its
    slicebuilder host, so repeated IPs are repeated slicebuilder hosts too, and
    this error, which names the option, must come before that check's."""
    published = {"tpu_mp_dp_xprof_session_id": b"session"}
    for i, ip in enumerate(host_ips):
        published[f"tpu_mp_dp_ip_{i}"] = ip.encode()
        published[f"tpu_mp_dp_sb_host_{i}"] = ip.encode()
        published[f"tpu_mp_dp_preset_sb_{i}"] = b""
    store = Mock()
    store.get.side_effect = published.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: host_ips[2])
    topology = Mock(return_value="1,2,2,2")
    monkeypatch.setattr(tpu_platform, "get_tpu_multihost_topology", topology)
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_size_local=1,
        data_parallel_rank=2,
        data_parallel_rpc_port=9000,
        data_parallel_master_ip="127.0.0.1",
        world_size=2,
        cpu_distributed_timeout=None,
    )
    with pytest.raises(ValueError) as error:
        mp.prepare_mp_multihost_dp_env(config, 8)
    message = str(error.value)
    assert f"with {repeated} more than once" in message
    assert '{"tpu_multiport_dp": {"enabled": true}}' in message
    topology.assert_not_called()
    assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ
    assert mp._DP_DONE_SENTINEL not in os.environ


@pytest.mark.parametrize(
    "tp_size, dp_size, dp_local, nnodes, expected",
    [
        (1, 1, 1, 1, 1),  # single rank
        (2, 4, 4, 1, 8),  # TP ranks of every local DP engine
        (16, 1, 1, 2, 8),  # nnodes > 1: only this node's TP ranks
        (8, 8, 0, 1, 0),  # no local DP engine
    ],
)
def test_local_tpu_worker_count(tp_size, dp_size, dp_local, nnodes, expected):
    pc = ParallelConfig(
        tensor_parallel_size=tp_size,
        data_parallel_size=dp_size,
        data_parallel_size_local=dp_local,
        nnodes=nnodes,
        distributed_executor_backend="mp" if nnodes > 1 else None,
    )
    assert mp.local_tpu_worker_count(pc) == expected


@pytest.mark.parametrize("mode", ["nnodes", "dp"])
def test_mp_ipv6_slicebuilder_uses_self_published_hosts(monkeypatch, bootstrap, mode):
    rendezvous, topology = bootstrap
    leader_dns = "vllm-lws-0.vllm-lws.default.svc.cluster.local"
    worker1_dns = "vllm-lws-0-1.vllm-lws.default.svc.cluster.local"
    rendezvous.return_value = (
        ["2001:db8::9", "2001:db8::a"],
        [leader_dns, worker1_dns],
        "session",
    )

    if mode == "nnodes":
        mp.prepare_mp_multihost_env(
            SimpleNamespace(
                nnodes=2,
                node_rank=0,
                local_world_size=4,
                master_addr=leader_dns,
                master_port=9000,
                cpu_distributed_timeout=None,
            )
        )
    else:
        assert mp.prepare_mp_multihost_dp_env(
            SimpleNamespace(
                data_parallel_size=4,
                data_parallel_size_local=2,
                data_parallel_rank=0,
                data_parallel_rpc_port=9000,
                data_parallel_master_ip=leader_dns,
                world_size=2,
                local_world_size=2,
                cpu_distributed_timeout=None,
            ),
            8,
        )

    topology.assert_called_once_with(8)
    expected = ",".join(
        f"{host}:{8070 + slot}"
        for host in (leader_dns, worker1_dns)
        for slot in range(4)
    )
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected


def test_rendezvous_publishes_local_lws_ipv6_hostname(monkeypatch):
    leader_dns = "vllm-lws-0.vllm-lws.default.svc.cluster.local"
    worker1_dns = "vllm-lws-0-1.vllm-lws.default.svc.cluster.local"
    monkeypatch.setenv("LWS_LEADER_ADDRESS", leader_dns)
    monkeypatch.setenv("LWS_WORKER_INDEX", "1")
    dns_map = {leader_dns: "2001:db8::9", worker1_dns: "2001:db8::a"}
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *a, **kw: (
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (dns_map[host], 0, 0, 0))]
            if host in dns_map
            else (_ for _ in ()).throw(socket.gaierror(f"unknown {host}"))
        ),
    )
    stored: dict[str, bytes] = {
        "test_ip_0": b"2001:db8::9",
        "test_sb_host_0": leader_dns.encode(),
        "test_xprof_session_id": b"99",
    }
    store = Mock()
    store.set.side_effect = lambda k, v: stored.__setitem__(k, v.encode())
    store.get.side_effect = stored.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: "fd00:1::a")

    host_ips, sb_hosts, session = mp._rendezvous_hosts(
        num_peers=2,
        peer_index=1,
        master_addr=leader_dns,
        port=9001,
        key_prefix="test",
        timeout=mp._RENDEZVOUS_TIMEOUT,
    )
    assert host_ips == ["2001:db8::9", "fd00:1::a"]
    assert sb_hosts == [leader_dns, worker1_dns]
    assert session == "99"


def test_the_rendezvous_store_is_vllms_cached_client_of_the_master(monkeypatch):
    from vllm.distributed import utils as vllm_utils

    client = Mock(return_value=object())
    monkeypatch.setattr(vllm_utils, "get_cached_tcp_store_client", client)
    config = SimpleNamespace(master_addr="10.0.0.1", master_port=9000)
    assert mp.rendezvous_store(config) is client.return_value
    client.assert_called_once_with("10.0.0.1", 9001)


def test_a_worker_reads_a_hosts_address_from_the_rendezvous():
    store = Mock()
    store.get.return_value = b"10.0.0.3"
    assert mp.node_ip(store, 2) == "10.0.0.3"
    store.get.assert_called_once_with("tpu_mp_nnodes_ip_2")


def test_hosts_that_cut_the_pipeline_differently_stop_at_the_rendezvous(monkeypatch):
    stored: dict[str, bytes] = {}
    store = Mock()
    store.set.side_effect = lambda k, v: stored.__setitem__(k, v.encode())
    store.get.side_effect = stored.__getitem__

    def _wait_strict(keys, _timeout):
        missing = [k for k in keys if k not in stored]
        if missing:
            raise AssertionError(f"store.wait on unset keys: {missing}")

    store.wait.side_effect = _wait_strict
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
    monkeypatch.delenv(mp._DONE_SENTINEL, raising=False)
    monkeypatch.setattr(mp, "resolve_local_slicebuilder_host", lambda ip: ip)
    monkeypatch.setattr(mp, "validate_slicebuilder_hosts", lambda _ips, hosts: hosts)

    # Host 0 runs with pp_slices=(4, 4); host 1 omits pp_slices (layout=None).
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    stored["tpu_mp_nnodes_ip_1"] = b"10.0.0.2"
    stored["tpu_mp_nnodes_sb_host_1"] = b"10.0.0.2"
    stored["tpu_mp_nnodes_slices_1"] = b""
    stored["tpu_mp_nnodes_preset_sb_1"] = b""
    with pytest.raises(ValueError, match=r"node 0: \[4,4\], node 1: one slice"):
        mp.prepare_mp_multihost_env(
            _sliced_config(0, 2, 4, pp=8), _layout((4, 4), 2, 4)
        )
    assert stored["tpu_mp_nnodes_slices_0"] == b"4,4"
    assert stored["tpu_mp_nnodes_preset_sb_0"] == b""

    # Host 1 now runs with layout=None against the keys host 0 actually wrote
    # (no manual seeding of preset_sb_0): both peers wait on the same keys and
    # hit the _check_slices mismatch instead of timing out in store.wait.
    stored.pop("tpu_mp_nnodes_ip_1")
    stored.pop("tpu_mp_nnodes_sb_host_1")
    stored.pop("tpu_mp_nnodes_slices_1")
    stored.pop("tpu_mp_nnodes_preset_sb_1")
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.2")
    with pytest.raises(ValueError, match=r"node 1: .*\[4,4\], node 1: one slice"):
        mp.prepare_mp_multihost_env(_sliced_config(1, 2, 4, pp=8), None)
    assert stored["tpu_mp_nnodes_slices_1"] == b""
    assert stored["tpu_mp_nnodes_preset_sb_1"] == b""


def _sliced_config(rank, nnodes, local_world_size, pp):
    return SimpleNamespace(
        nnodes=nnodes,
        node_rank=rank,
        local_world_size=local_world_size,
        master_addr="10.0.0.1",
        master_port=9000,
        pipeline_parallel_size=pp,
        world_size=nnodes * local_world_size,
        cpu_distributed_timeout=None,
    )


def _layout(stages, nnodes, local_world_size):
    """The cut of ``stages`` stages per slice, a stage spanning
    ``world_size // sum(stages)`` workers."""
    config = SimpleNamespace(
        additional_config={"pp_slices": list(stages)},
        parallel_config=_sliced_config(0, nnodes, local_world_size, sum(stages)),
    )
    return pp_slices.pipeline_slices(config)


def _hosts(count):
    ips = [f"10.0.0.{i + 1}" for i in range(count)]
    return ips, [f"sb-{i}" for i in range(count)], "session"


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_a_slice_of_two_hosts_describes_its_own_hosts(bootstrap, rank):
    rendezvous, topology = bootstrap
    rendezvous.return_value = _hosts(4)
    layout = _layout((4, 4), 4, 4)
    mp.prepare_mp_multihost_env(_sliced_config(rank, 4, 4, pp=8), layout)
    # The rendezvous spans every host of the engine, which compare slices.
    rendezvous.assert_called_once_with(
        num_peers=4,
        peer_index=rank,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="tpu_mp_nnodes",
        timeout=timedelta(seconds=300),
        slices=[4, 4],
        preset_sb="",
    )
    first = rank // 2 * 2
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
        f"sb-{host}:{8070 + port}" for host in (first, first + 1) for port in range(4)
    )
    topology.assert_called_once_with(8)
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "1,2,2,2"
    assert os.environ["MASTER_ADDR"] == f"10.0.0.{first + 1}"
    assert os.environ["MASTER_PORT"] == "9000"
    assert os.environ["TPU_NUM_HOSTS"] == "2"
    assert os.environ["NODE_RANK"] == str(rank % 2)
    assert os.environ["TORCH_TPU_XPROF_SESSION_ID"] == "session"
    assert os.environ[mp._DONE_SENTINEL] == "4"


_LAUNCHER_ENV = {
    "MASTER_ADDR": "10.9.9.9",
    "MASTER_PORT": "1234",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES": "elsewhere:1",
    "TORCH_TPU_TOPOLOGY": "9,9,9",
    "TPU_NUM_HOSTS": "9",
    "NODE_RANK": "9",
}


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("exported", [False, True], ids=["clean", "launcher_env"])
def test_a_slice_of_one_host_starts_like_a_one_host_deployment(
    monkeypatch, bootstrap, rank, exported
):
    rendezvous, topology = bootstrap
    rendezvous.return_value = _hosts(2)
    if exported:
        for key, value in _LAUNCHER_ENV.items():
            monkeypatch.setenv(key, value)
    seen = {}

    def single_host(world_size):
        seen["world_size"] = world_size
        seen["env"] = {key: os.environ.get(key) for key in _LAUNCHER_ENV}

    monkeypatch.setattr(
        tpu_platform.TpuPlatform, "_prepare_singlehost_tpu_env", single_host
    )
    mp.prepare_mp_multihost_env(
        _sliced_config(rank, 2, 8, pp=16), _layout((8, 8), 2, 8)
    )
    rendezvous.assert_called_once()
    topology.assert_not_called()
    # It starts from none of what describes a mesh of several hosts, as a
    # one-host deployment that set none of them would.
    assert seen == {"world_size": 8, "env": dict.fromkeys(_LAUNCHER_ENV)}
    assert os.environ["TORCH_TPU_XPROF_SESSION_ID"] == "session"
    assert os.environ[mp._DONE_SENTINEL] == "2"


@pytest.mark.parametrize(
    ("stages", "rank", "hosts"),
    [
        ((2, 1), 0, (0, 1)),
        ((2, 1), 1, (0, 1)),
        ((1, 2), 1, (1, 2)),
        ((1, 2), 2, (1, 2)),
    ],
)
def test_a_slice_of_two_hosts_next_to_a_slice_of_one(bootstrap, stages, rank, hosts):
    """Three hosts of four ranks, a stage a host, as stages [2, 1] or [1, 2]."""
    rendezvous, topology = bootstrap
    rendezvous.return_value = _hosts(3)
    mp.prepare_mp_multihost_env(_sliced_config(rank, 3, 4, pp=3), _layout(stages, 3, 4))
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
        f"sb-{host}:{8070 + port}" for host in hosts for port in range(4)
    )
    topology.assert_called_once_with(8)
    assert os.environ["MASTER_ADDR"] == f"10.0.0.{hosts[0] + 1}"
    assert os.environ["TPU_NUM_HOSTS"] == "2"
    assert os.environ["NODE_RANK"] == str(rank - hosts[0])


@pytest.mark.parametrize(("stages", "rank"), [((2, 1), 2), ((1, 2), 0)])
def test_the_slice_of_one_host_next_to_a_larger_one_starts_alone(
    monkeypatch, bootstrap, stages, rank
):
    rendezvous, topology = bootstrap
    rendezvous.return_value = _hosts(3)
    single_host = Mock()
    monkeypatch.setattr(
        tpu_platform.TpuPlatform, "_prepare_singlehost_tpu_env", single_host
    )
    mp.prepare_mp_multihost_env(_sliced_config(rank, 3, 4, pp=3), _layout(stages, 3, 4))
    single_host.assert_called_once_with(4)
    topology.assert_not_called()
    for key in ("MASTER_ADDR", "TORCH_TPU_SLICEBUILDER_ADDRESSES", "TPU_NUM_HOSTS"):
        assert key not in os.environ


def test_mp_bootstrap_preserves_preset_slicebuilder_addresses(monkeypatch, bootstrap):
    monkeypatch.setenv(
        "TORCH_TPU_SLICEBUILDER_ADDRESSES", " 10.0.0.1:18001 , 10.0.0.2:19005 "
    )
    config = SimpleNamespace(
        nnodes=2,
        node_rank=0,
        local_world_size=1,
        master_addr="10.0.0.1",
        master_port=9000,
        cpu_distributed_timeout=None,
    )
    mp.prepare_mp_multihost_env(config)
    assert (
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
        == "10.0.0.1:18001,10.0.0.2:19005"
    )
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "1,2,2,2"
    assert os.environ["TPU_NUM_HOSTS"] == "2"
    assert os.environ["NODE_RANK"] == "0"


def test_mp_bootstrap_rejects_wrong_count_preset_slicebuilder_addresses(
    monkeypatch, bootstrap
):
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "10.0.0.1:18001")
    config = SimpleNamespace(
        nnodes=2,
        node_rank=0,
        local_world_size=2,
        master_addr="10.0.0.1",
        master_port=9000,
        cpu_distributed_timeout=None,
    )
    with pytest.raises(ValueError, match="4 non-empty comma-separated entries"):
        mp.prepare_mp_multihost_env(config)


def test_mp_bootstrap_derives_when_preset_slicebuilder_is_blank(monkeypatch, bootstrap):
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "   ")
    config = SimpleNamespace(
        nnodes=2,
        node_rank=0,
        local_world_size=1,
        master_addr="10.0.0.1",
        master_port=9000,
        cpu_distributed_timeout=None,
    )
    mp.prepare_mp_multihost_env(config)
    assert (
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == "10.0.0.1:8070,10.0.0.2:8070"
    )


def test_dp_bootstrap_preserves_preset_slicebuilder_addresses(monkeypatch, bootstrap):
    preset = "10.0.0.1:21000,10.0.0.1:21001,10.0.0.2:22000,10.0.0.2:22001"
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", preset)
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_rpc_port=9000,
        data_parallel_master_ip="10.0.0.1",
        world_size=1,
        local_world_size=1,
        cpu_distributed_timeout=None,
    )
    assert mp.prepare_mp_multihost_dp_env(config, 4)
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == preset
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "1,2,2,2"


def test_dp_bootstrap_rejects_wrong_count_preset_slicebuilder_addresses(
    monkeypatch, bootstrap
):
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "10.0.0.1:21000,,10.0.0.2:1")
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_rpc_port=9000,
        data_parallel_master_ip="10.0.0.1",
        world_size=1,
        local_world_size=1,
        cpu_distributed_timeout=None,
    )
    with pytest.raises(ValueError, match="4 non-empty comma-separated entries"):
        mp.prepare_mp_multihost_dp_env(config, 4)


def test_sliced_pipeline_overrides_preset_slicebuilder_addresses(
    monkeypatch, bootstrap
):
    rendezvous, _ = bootstrap
    rendezvous.return_value = _hosts(3)
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "preset-0:1,preset-1:2")
    mp.prepare_mp_multihost_env(_sliced_config(0, 3, 4, pp=3), _layout((2, 1), 3, 4))
    rendezvous.assert_called_once_with(
        num_peers=3,
        peer_index=0,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="tpu_mp_nnodes",
        timeout=timedelta(seconds=300),
        slices=[2, 1],
        preset_sb="",
    )
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
        f"sb-{host}:{8070 + port}" for host in (0, 1) for port in range(4)
    )


@pytest.mark.parametrize(
    "peer0_preset,peer1_preset,expected_msg",
    [
        (
            "10.0.0.1:18001,10.0.0.2:18002",
            "10.0.0.1:19001,10.0.0.2:19002",
            "mismatched TORCH_TPU_SLICEBUILDER_ADDRESSES",
        ),
        (
            "10.0.0.1:18001,10.0.0.2:18002",
            "",
            "node 1: unset",
        ),
    ],
    ids=["different_values", "only_one_host_set"],
)
def test_rendezvous_rejects_mismatched_preset_slicebuilder_addresses(
    monkeypatch, peer0_preset, peer1_preset, expected_msg
):
    stored = {
        "test_ip_0": b"10.0.0.1",
        "test_ip_1": b"10.0.0.2",
        "test_sb_host_0": b"",
        "test_sb_host_1": b"10.0.0.2" if not peer1_preset else b"",
        "test_preset_sb_1": peer1_preset.encode(),
        "test_xprof_session_id": b"99",
    }
    store = Mock()
    store.set.side_effect = lambda k, v: stored.__setitem__(k, v.encode())
    store.get.side_effect = stored.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    resolve = Mock(side_effect=AssertionError("should not resolve"))
    validate = Mock(side_effect=AssertionError("should not validate"))
    monkeypatch.setattr(mp, "resolve_local_slicebuilder_host", resolve)
    monkeypatch.setattr(mp, "validate_slicebuilder_hosts", validate)
    with pytest.raises(ValueError, match=expected_msg):
        mp._rendezvous_hosts(
            num_peers=2,
            peer_index=0,
            master_addr="10.0.0.1",
            port=9001,
            key_prefix="test",
            timeout=mp._RENDEZVOUS_TIMEOUT,
            preset_sb=peer0_preset,
        )
    resolve.assert_not_called()
    validate.assert_not_called()


def test_rendezvous_matches_preset_after_entry_whitespace_normalization(monkeypatch):
    stored = {
        "test_ip_0": b"10.0.0.1",
        "test_ip_1": b"10.0.0.2",
        "test_sb_host_0": b"",
        "test_sb_host_1": b"",
        "test_preset_sb_1": b"10.0.0.1:18001,10.0.0.2:18002",
        "test_xprof_session_id": b"99",
    }
    store = Mock()
    store.set.side_effect = lambda k, v: stored.__setitem__(k, v.encode())
    store.get.side_effect = stored.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    monkeypatch.setattr(mp.time, "time_ns", lambda: 99)
    host_ips, sb_hosts, session = mp._rendezvous_hosts(
        num_peers=2,
        peer_index=0,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="test",
        timeout=mp._RENDEZVOUS_TIMEOUT,
        preset_sb=" 10.0.0.1:18001 , 10.0.0.2:18002 ",
    )
    assert host_ips == ["10.0.0.1", "10.0.0.2"]
    assert sb_hosts == ["", ""]
    assert session == "99"
    assert stored["test_preset_sb_0"] == b"10.0.0.1:18001,10.0.0.2:18002"


@pytest.mark.parametrize("mode", ["nnodes", "dp"])
def test_mp_preset_ipv6_skips_hostname_resolution_and_dns_validation(monkeypatch, mode):
    preset = "pod-0.svc:18001,pod-1.svc:18002"
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", preset)
    key_prefix = "tpu_mp_nnodes" if mode == "nnodes" else "tpu_mp_dp"
    stored = {
        f"{key_prefix}_ip_1": b"2001:db8::2",
        f"{key_prefix}_sb_host_1": b"",
        f"{key_prefix}_preset_sb_1": preset.encode(),
        f"{key_prefix}_xprof_session_id": b"99",
    }
    if mode == "nnodes":
        stored[f"{key_prefix}_slices_1"] = b""
    store = Mock()
    store.set.side_effect = lambda k, v: stored.__setitem__(k, v.encode())
    store.get.side_effect = stored.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: "2001:db8::1")
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        Mock(side_effect=AssertionError("DNS must not be queried")),
    )
    resolve = Mock(side_effect=AssertionError("resolve_local_slicebuilder_host called"))
    validate = Mock(side_effect=AssertionError("validate_slicebuilder_hosts called"))
    monkeypatch.setattr(mp, "resolve_local_slicebuilder_host", resolve)
    monkeypatch.setattr(mp, "validate_slicebuilder_hosts", validate)
    topology = Mock(return_value="1,2,2,2")
    monkeypatch.setattr(tpu_platform, "get_tpu_multihost_topology", topology)

    if mode == "nnodes":
        mp.prepare_mp_multihost_env(
            SimpleNamespace(
                nnodes=2,
                node_rank=0,
                local_world_size=1,
                master_addr="2001:db8::1",
                master_port=9000,
                cpu_distributed_timeout=None,
            )
        )
    else:
        assert mp.prepare_mp_multihost_dp_env(
            SimpleNamespace(
                data_parallel_size=2,
                data_parallel_size_local=1,
                data_parallel_rank=0,
                data_parallel_rpc_port=9000,
                data_parallel_master_ip="2001:db8::1",
                world_size=1,
                local_world_size=1,
                cpu_distributed_timeout=None,
            ),
            2,
        )

    resolve.assert_not_called()
    validate.assert_not_called()
    assert stored[f"{key_prefix}_sb_host_0"] == b""
    assert stored[f"{key_prefix}_preset_sb_0"] == preset.encode()
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == preset
    topology.assert_called_once_with(2)


def test_rendezvous_empty_preset_sb_waits_and_validates_sb_hosts(monkeypatch):
    stored = {
        "test_ip_1": b"2001:db8::2",
        "test_sb_host_1": b"pod-1.svc",
        "test_preset_sb_1": b"",
    }
    store = Mock()
    store.set.side_effect = lambda k, v: stored.__setitem__(k, v.encode())
    store.get.side_effect = stored.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    monkeypatch.setattr(mp, "get_ip", lambda: "2001:db8::1")
    monkeypatch.setattr(mp.time, "time_ns", lambda: 12345)
    resolve = Mock(return_value="pod-0.svc")
    validate = Mock(side_effect=lambda _ips, hosts: hosts)
    monkeypatch.setattr(mp, "resolve_local_slicebuilder_host", resolve)
    monkeypatch.setattr(mp, "validate_slicebuilder_hosts", validate)

    host_ips, sb_hosts, session = mp._rendezvous_hosts(
        num_peers=2,
        peer_index=0,
        master_addr="2001:db8::1",
        port=9001,
        key_prefix="test",
        timeout=mp._RENDEZVOUS_TIMEOUT,
        preset_sb="",
    )
    assert host_ips == ["2001:db8::1", "2001:db8::2"]
    assert sb_hosts == ["pod-0.svc", "pod-1.svc"]
    assert session == "12345"
    resolve.assert_called_once_with("2001:db8::1")
    validate.assert_called_once_with(
        ["2001:db8::1", "2001:db8::2"], ["pod-0.svc", "pod-1.svc"]
    )
    assert store.set.call_args_list == [
        call("test_ip_0", "2001:db8::1"),
        call("test_sb_host_0", "pod-0.svc"),
        call("test_preset_sb_0", ""),
        call("test_xprof_session_id", "12345"),
    ]
    wait_keys = store.wait.call_args.args[0]
    assert "test_preset_sb_0" in wait_keys
    assert "test_preset_sb_1" in wait_keys
