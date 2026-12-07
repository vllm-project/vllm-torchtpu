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


@pytest.mark.parametrize("rank", [0, 1])
def test_rendezvous_orders_peers_and_shares_session(monkeypatch, rank):
    values = {
        "test_ip_0": b"10.0.0.1",
        "test_ip_1": b"10.0.0.2",
        "test_sb_host_0": b"10.0.0.1",
        "test_sb_host_1": b"10.0.0.2",
        "test_xprof_session_id": b"12345",
    }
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
    ) == (["10.0.0.1", "10.0.0.2"], ["10.0.0.1", "10.0.0.2"], "12345")
    create_store.assert_called_once_with(
        host_name="10.0.0.1",
        port=9001,
        world_size=2,
        is_master=rank == 0,
        timeout=timedelta(seconds=300),
    )
    expected_sets = [
        call(f"test_ip_{rank}", f"10.0.0.{rank + 1}"),
        call(f"test_sb_host_{rank}", f"10.0.0.{rank + 1}"),
    ]
    if rank == 0:
        expected_sets.append(call("test_xprof_session_id", "12345"))
    assert store.set.call_args_list == expected_sets
    store.wait.assert_called_once_with(list(values), timedelta(seconds=300))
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
def test_mp_bootstrap_and_reentry(monkeypatch, bootstrap, rank, base_port):
    rendezvous, topology = bootstrap
    if base_port is not None:
        monkeypatch.setenv("TORCH_TPU_BASE_PORT", base_port)
    config = SimpleNamespace(
        nnodes=2,
        node_rank=rank,
        local_world_size=4,
        master_addr="10.0.0.1",
        master_port=9000,
    )
    mp.prepare_mp_multihost_env(config)
    rendezvous.assert_called_once_with(
        num_peers=2,
        peer_index=rank,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="tpu_mp_nnodes",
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
    )
    assert mp.prepare_mp_multihost_dp_env(config, 8)
    rendezvous.assert_called_once_with(
        num_peers=2,
        peer_index=peer,
        master_addr="10.0.0.1",
        port=9001,
        key_prefix="tpu_mp_dp",
        check_host_ips=ANY,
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
    assert '{"tpu_multiport_dp": {"enabled": true, "multihost": true}}' in message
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
    from vllm.config import ParallelConfig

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
    )
    assert host_ips == ["2001:db8::9", "fd00:1::a"]
    assert sb_hosts == [leader_dns, worker1_dns]
    assert session == "99"


def _stub_multiport_store(monkeypatch, host_ips, sb_hosts, *, session="77"):
    published = {"tpu_mp_multiport_dp_xprof_session_id": session.encode()}
    for i, (ip, sb) in enumerate(zip(host_ips, sb_hosts)):
        published[f"tpu_mp_multiport_dp_ip_{i}"] = ip.encode()
        published[f"tpu_mp_multiport_dp_sb_host_{i}"] = sb.encode()
    store = Mock()
    store.get.side_effect = published.__getitem__
    monkeypatch.setattr(mp.dist, "TCPStore", Mock(return_value=store))
    return store


def test_multiport_dp_rejects_uneven_ranks_per_host(monkeypatch):
    host_ips = ["10.0.0.1", "10.0.0.1", "10.0.0.1", "10.0.0.2"]
    _stub_multiport_store(monkeypatch, host_ips, host_ips)
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    topology = Mock(return_value="1,2,2,2")
    monkeypatch.setattr(tpu_platform, "get_tpu_multihost_topology", topology)
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_rank=0,
        data_parallel_master_ip="10.0.0.1",
        world_size=2,
    )
    with pytest.raises(ValueError, match="same number of DP ranks on every host"):
        mp.prepare_mp_multihost_multiport_dp_env(config, 8, rendezvous_port=9002)
    topology.assert_not_called()
    assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ
    assert mp._DP_DONE_SENTINEL not in os.environ


def test_multiport_dp_rejects_inconsistent_sb_host_on_same_ip(monkeypatch):
    host_ips = ["10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.2"]
    sb_hosts = ["pod-0.svc", "pod-other.svc", "pod-1.svc", "pod-1.svc"]
    _stub_multiport_store(monkeypatch, host_ips, sb_hosts)
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_rank=0,
        data_parallel_master_ip="10.0.0.1",
        world_size=2,
    )
    with pytest.raises(ValueError, match="inconsistent slicebuilder hosts"):
        mp.prepare_mp_multihost_multiport_dp_env(config, 8, rendezvous_port=9002)


def test_multiport_dp_groups_canonical_ipv6_hosts_with_lws_dns(monkeypatch):
    leader_dns = "vllm-lws-0.vllm-lws.default.svc.cluster.local"
    worker1_dns = "vllm-lws-0-1.vllm-lws.default.svc.cluster.local"
    dns_map = {leader_dns: "fd00:1::9", worker1_dns: "fd00:1::a"}
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *a, **kw: (
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (dns_map[host], 0, 0, 0))]
            if host in dns_map
            else (_ for _ in ()).throw(socket.gaierror(f"unknown {host}"))
        ),
    )
    # Ranks 0 and 1 are the same IPv6 host in different literal forms.
    host_ips = ["fd00:1::0:9", "fd00:1::9", "fd00:1::a", "fd00:1::0:a"]
    sb_hosts = [leader_dns, leader_dns, worker1_dns, worker1_dns]
    _stub_multiport_store(monkeypatch, host_ips, sb_hosts)
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    topology = Mock(return_value="2,2,2")
    monkeypatch.setattr(tpu_platform, "get_tpu_multihost_topology", topology)
    monkeypatch.setenv("TORCH_TPU_BASE_PORT", "8070")
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_rank=1,
        data_parallel_master_ip=leader_dns,
        world_size=2,
    )
    assert mp.prepare_mp_multihost_multiport_dp_env(config, 8, rendezvous_port=9002)
    topology.assert_called_once_with(8)
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
        f"{host}:{8070 + slot}"
        for host in (leader_dns, worker1_dns)
        for slot in range(4)
    )
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "2,2,2"


def test_multiport_dp_single_host_rendezvous_defers_topology_to_pci_scan(monkeypatch):
    host_ips = ["10.0.0.1"] * 4
    _stub_multiport_store(monkeypatch, host_ips, host_ips)
    monkeypatch.setattr(mp, "get_ip", lambda: "10.0.0.1")
    topology = Mock(return_value="should-not-run")
    monkeypatch.setattr(tpu_platform, "get_tpu_multihost_topology", topology)
    monkeypatch.setenv("TORCH_TPU_BASE_PORT", "8070")
    config = SimpleNamespace(
        data_parallel_size=4,
        data_parallel_rank=2,
        data_parallel_master_ip="10.0.0.1",
        world_size=2,
    )
    assert (
        mp.prepare_mp_multihost_multiport_dp_env(config, 8, rendezvous_port=9002)
        is False
    )
    topology.assert_not_called()
    assert "TORCH_TPU_TOPOLOGY" not in os.environ
    assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
        f"10.0.0.1:{8070 + slot}" for slot in range(8)
    )
