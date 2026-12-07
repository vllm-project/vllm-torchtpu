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
"""Same-slice rank binding and isolation from the model's default world."""

import os
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.distributed import ici_world


def _config(role, index=0, store_port=29750) -> Any:
    pc = SimpleNamespace(
        world_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        data_parallel_size_local=1,
        data_parallel_index=0,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
        enable_elastic_ep=False,
        enable_eplb=False,
        nnodes=1,
        distributed_timeout_seconds=20,
    )
    kv = SimpleNamespace(
        kv_connector="TPURaidenConnector",
        kv_role=role,
        is_kv_producer=role == "kv_producer",
        kv_connector_extra_config={
            "ici_replica_index": index,
            "ici_store_port": store_port,
        },
    )
    return SimpleNamespace(parallel_config=pc, kv_transfer_config=kv)


def _sharded_config(role, dp_rank, port=29750):
    config = _config(role, store_port=port)
    config.parallel_config.__dict__.update(
        world_size=2,
        tensor_parallel_size=2,
        data_parallel_size=4,
        data_parallel_size_local=4,
        data_parallel_index=dp_rank,
        decode_context_parallel_size=2,
        enable_expert_parallel=True,
    )
    return config


def _role_addresses():
    return ",".join(
        f"{host}:{8070 + i}" for host in ("127.0.0.1", "localhost") for i in range(8)
    )


def _env(addresses):
    return {
        "TPU_KV_RESHARD_TRANSPORT": "ici",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "LIBTPU_INIT_ARGS": "--xla_jf_emit_global_barrier_at_start=false",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": addresses,
        "TORCH_TPU_TOPOLOGY": str(len(addresses.split(","))),
        "MASTER_PORT": "29500",
    }


def test_ici_placement():
    with patch.dict(os.environ, _env("p:8000,p:8001,d:8000,d:8001"), clear=True):
        p = ici_world.ici_placement(_config("kv_producer", 1))
        d = ici_world.ici_placement(_config("kv_consumer", 1))
        assert (p.rank, d.rank, p.role_size) == (1, 3, 2)
        assert d.worker_env()["LOCAL_RANK"] == "1"
        assert d.worker_env()["WORLD_SIZE"] == "4"
        assert d.worker_env()["MASTER_ADDR"] == "p"
        assert d.worker_env()["NODE_RANK"] == "1"


@pytest.mark.parametrize(
    "field,value",
    [
        ("world_size", 2),
        ("data_parallel_size", 2),
        ("enable_expert_parallel", True),
        ("decode_context_parallel_size", 2),
        ("nnodes", 2),
    ],
)
def test_reject_unsupported_model(field, value):
    config = _config("kv_consumer")
    setattr(config.parallel_config, field, value)
    with pytest.raises(ValueError, match="single-worker"):
        ici_world.ici_placement(config)


@pytest.mark.parametrize(
    "override,match",
    [
        ({"LIBTPU_INIT_ARGS": ""}, "barrier"),
        ({"TORCH_TPU_SLICEBUILDER_ADDRESSES": "p:1,p:1"}, "unique"),
        ({"TORCH_TPU_SLICEBUILDER_ADDRESSES": "p:1,d:1,p:2"}, "even"),
        ({"MEGASCALE_NUM_SLICES": "2"}, "one physical slice"),
        ({"VLLM_DISTRIBUTED_USE_SPLIT_GROUP": "1"}, "SPLIT_GROUP"),
        ({"TORCH_TPU_DEVICES_PER_HOST": "4"}, "parent-PID"),
    ],
)
def test_invalid_slice_env(override, match):
    with (
        patch.dict(os.environ, _env("p:8000,d:8000") | override, clear=True),
        pytest.raises(ValueError, match=match),
    ):
        ici_world.ici_placement(_config("kv_producer"))


def _run_rank(rank, port, tmpdir):
    config = _config("kv_consumer" if rank else "kv_producer", store_port=port)
    # Use real TCP rendezvous, two native Gloo ranks and two independent c10d
    # default worlds. Only the hardware-specific group factory is replaced.
    os.environ.update(_env("127.0.0.1:8070,127.0.0.1:8071"))
    os.environ.update(ici_world.ici_placement(config).worker_env())
    with patch.object(ici_world, "_create_slice_group", dist.ProcessGroupGloo):
        ici_world.init_ici_world(config)
    assert not dist.is_initialized()
    group = ici_world.get_ici_world()
    dist.init_process_group(
        "gloo",
        rank=0,
        world_size=1,
        init_method=f"file://{tmpdir}/model-{rank}",
        timeout=timedelta(seconds=20),
    )
    try:
        assert (dist.get_rank(), dist.get_world_size()) == (0, 1)
        assert (group.rank, group.peer_rank) == (rank, 1 - rank)
        tensor = torch.tensor([13 if rank == 0 else 0])
        if rank == 0:
            group.group.send([tensor], 1, 0).wait()
            assert group.store.get("decoded") == b"13"
        else:
            group.group.recv([tensor], 0, 0).wait()
            group.store.set("decoded", str(tensor.item()))
    finally:
        dist.destroy_process_group()


def test_two_independent_model_worlds(tmp_path):
    from vllm.utils.network_utils import get_open_port

    torch.multiprocessing.spawn(
        _run_rank, nprocs=2, args=(get_open_port(), str(tmp_path))
    )


def test_dp4_tp2_workers_have_distinct_slice_and_role_ranks():
    with patch.dict(os.environ, _env(_role_addresses()), clear=True):
        for rank in range(16):
            role = "kv_producer" if rank < 8 else "kv_consumer"
            config = _sharded_config(role, (rank % 8) // 2)
            layout = ici_world.ici_placement(config, rank % 2)
            assert (layout.rank, layout.role_size) == (rank, 8)
            assert (layout.engine_rank, layout.engine_size) == (rank % 8, 8)
            assert layout.worker_env()["TPU_VISIBLE_CHIPS"] == str(rank % 8)
            assert layout.worker_env()["RANK"] == str(rank)


@pytest.mark.parametrize(
    "addresses, index, match",
    [
        ("p:8070,d:8070", 0, "eight addresses"),
        (_role_addresses(), 1, "ici_replica_index=0"),
        (_role_addresses().replace("localhost:8077", "other:8077"), 0, "local"),
    ],
)
def test_reject_incomplete_or_ambiguous_sharded_roles(addresses, index, match):
    config = _sharded_config("kv_consumer", 0)
    config.kv_transfer_config.kv_connector_extra_config["ici_replica_index"] = index
    with (
        patch.dict(os.environ, _env(addresses), clear=True),
        pytest.raises(ValueError, match=match),
    ):
        ici_world.ici_placement(config)


def _run_sharded_rank(rank, port):
    from vllm.config import ParallelConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.platforms.interface import UnspecifiedPlatform

    engine_rank = rank % 8
    dp_rank, tp_rank = divmod(engine_rank, 2)
    role = "kv_producer" if rank < 8 else "kv_consumer"
    config = _config(role, store_port=port)
    config.parallel_config = ParallelConfig(
        data_parallel_size=4,
        data_parallel_size_local=4,
        data_parallel_rank=dp_rank,
        tensor_parallel_size=2,
        decode_context_parallel_size=2,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        distributed_timeout_seconds=60,
    )
    config.engram_config = None
    config.model_config = None
    os.environ.update(_env(_role_addresses()))
    os.environ.update(ici_world.ici_placement(config, tp_rank).worker_env())
    with patch.object(ici_world, "_create_slice_group", dist.ProcessGroupGloo):
        ici_world.init_ici_world(config, tp_rank, backend="gloo")
    world = ici_world.get_ici_world()
    try:
        assert (world.engine_rank, world.engine_size) == (engine_rank, 8)
        assert (dist.get_rank(), dist.get_world_size()) == (engine_rank, 8)
        # Run vLLM's normal model group initialization on CPU. Only its
        # process-local shared-memory broadcaster is irrelevant to this test.
        with (
            set_current_vllm_config(config),
            patch("vllm.platforms.current_platform", UnspecifiedPlatform()),
            patch(
                "vllm.distributed.device_communicators.shm_broadcast."
                "MessageQueue.create_from_process_group",
                return_value=None,
            ),
        ):
            ps.init_distributed_environment(
                world_size=2, rank=tp_rank, local_rank=engine_rank, backend="gloo"
            )
            ps.ensure_model_parallel_initialized(
                2, 1, decode_context_model_parallel_size=2
            )
        pair = [dp_rank * 2, dp_rank * 2 + 1]
        for group, members in (
            (ps.get_tp_group(), pair),
            (ps.get_dcp_group(), pair),
            (ps.get_dp_group(), list(range(tp_rank, 8, 2))),
            (ps.get_ep_group(), list(range(8))),
        ):
            assert group.ranks == members
            value = torch.tensor([rank])
            dist.all_reduce(value, group=group.device_group)
            assert value.item() == sum(r + 8 * (rank // 8) for r in members)
        if rank < 8:
            value = torch.tensor([rank])
            dist.all_reduce(value)  # EP spans the producer role only.
            assert value.item() == 28
            value += rank
            world.group.send([value], world.peer_rank, 0).wait()
            assert world.store.get(f"received/{rank}") == b"ok"
        else:
            value = torch.zeros(1, dtype=torch.int64)
            world.group.recv([value], world.peer_rank, 0).wait()
            assert value.item() == 28 + engine_rank
            world.store.set(f"received/{engine_rank}", "ok")
        if rank == 0:
            for peer in range(1, 16):
                world.store.get(f"complete/{peer}")
        else:
            world.store.set(f"complete/{rank}", "ok")
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def test_sharded_model_worlds():
    from vllm.utils.network_utils import get_open_port

    torch.multiprocessing.spawn(_run_sharded_rank, nprocs=16, args=(get_open_port(),))
