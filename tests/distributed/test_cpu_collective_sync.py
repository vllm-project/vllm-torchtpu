"""TPU_CPU_COLLECTIVE_DEVICE_SYNC: off wraps nothing; "load" syncs before gloo collectives only inside load."""

import os
import socket

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.distributed import cpu_collective_sync as ccs


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def gloo_group():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    yield dist.new_group([0], backend="gloo")
    dist.destroy_process_group()


@pytest.fixture
def syncs(monkeypatch):
    calls = []
    monkeypatch.setattr(ccs, "_sync", lambda: calls.append(1))
    yield calls
    ccs.uninstall()


def _env(monkeypatch, value):
    monkeypatch.setattr(ccs.envs, "TPU_CPU_COLLECTIVE_DEVICE_SYNC", value, raising=False)


def test_off_wraps_nothing(monkeypatch, gloo_group, syncs):
    _env(monkeypatch, "")
    orig = {n: getattr(dist, n) for n in ccs._NAMES if hasattr(dist, n)}
    with ccs.during_load():
        assert all(getattr(dist, n) is f for n, f in orig.items())
        out = [torch.zeros(2)]
        dist.all_gather(out, torch.ones(2), group=gloo_group)
    assert syncs == [] and torch.equal(out[0], torch.ones(2))


def test_load_syncs_inside_and_restores(monkeypatch, gloo_group, syncs):
    _env(monkeypatch, "load")
    orig = dist.all_gather_object
    with ccs.during_load():
        assert dist.all_gather_object is not orig
        seen = [None]
        dist.all_gather_object(seen, {"r": 0}, group=gloo_group)
        out = [torch.zeros(3)]
        dist.all_gather(out, torch.arange(3.0), group=gloo_group)
        dist.barrier(group=gloo_group)
    assert seen == [{"r": 0}] and torch.equal(out[0], torch.arange(3.0))
    assert len(syncs) == 3
    assert dist.all_gather_object is orig
    dist.all_gather_object([None], 1, group=gloo_group)
    assert len(syncs) == 3


def test_all_stays_installed(monkeypatch, gloo_group, syncs):
    _env(monkeypatch, "all")
    with ccs.during_load():
        pass
    dist.barrier(group=gloo_group)
    assert len(syncs) == 1


def test_site_is_the_caller(monkeypatch, gloo_group, syncs, caplog):
    _env(monkeypatch, "load")
    sites = []
    monkeypatch.setattr(ccs, "_site", lambda: sites.append(ccs.sys._getframe(2).f_code.co_name) or "x")
    with ccs.during_load():
        dist.barrier(group=gloo_group)
    assert sites == ["test_site_is_the_caller"]


def test_bad_value(monkeypatch):
    _env(monkeypatch, "yes")
    with pytest.raises(ValueError):
        ccs.mode()
