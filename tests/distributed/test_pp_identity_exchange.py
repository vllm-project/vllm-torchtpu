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
"""Staging pool and cross-stage exchange of the PP identity producer."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_exchange as pex
from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_staging as pst

from . import pp_identity_exchange_check as check

# GLM-5.2-FP8 config.json (gs://cloud-devkit/ckpt/hf/zai-org/GLM-5.2-FP8,
# generation 1786061774471258).
_GLM52 = SimpleNamespace(
    num_hidden_layers=78,
    num_nextn_predict_layers=1,
    index_topk_freq=4,
    index_skip_topk_offset=3,
)
_REAL_SHAPES = {
    "nope": ((256, 128), torch.int32),
    "rope": ((32, 128), torch.int32),
    "idx": ((33, 4, 256), torch.uint8),
}


def test_glm52_decode_caches_match_the_j83_admission():
    kinds = pst.glm_decode_layer_kinds(_GLM52)
    # j-83aa632f decode: mla.nope 79, mla.rope 79, dsa.idx 22 (measured).
    assert list(kinds.values()).count(pst.MLA) == 79
    assert list(kinds.values()).count(pst.IDX) == 22
    assert list(kinds) == sorted(kinds)
    assert kinds["model.layers.78.self_attn.indexer.k_cache"] == pst.IDX
    assert "model.layers.3.self_attn.indexer.k_cache" not in kinds


def test_real_staging_block_and_budget():
    kinds = pst.glm_decode_layer_kinds(_GLM52)
    block = pst.staging_block_bytes(kinds, _REAL_SHAPES)
    # j83 page bytes: nope 131072, rope 16384, idx 33792.
    assert block == 79 * (131072 + 16384) + 22 * 33792 == 12_392_448
    assert pst.staging_num_blocks(3_000_000_000, block) == 242
    with pytest.raises(ValueError, match="holds no"):
        pst.staging_num_blocks(1000, block)


def test_staging_caches_follow_the_decode_order_and_shapes():
    kinds = pst.decode_layer_kinds(12, lambda i: i in (0, 11))
    shapes = {
        "nope": ((16, 4), torch.int32),
        "rope": ((2, 16), torch.int32),
        "idx": ((3, 4, 16), torch.uint8),
    }
    staging = pst.allocate_staging(kinds, shapes, 5, "cpu")
    assert list(staging) == list(kinds)
    assert list(staging)[:3] == [
        "model.layers.0.self_attn.attn",
        "model.layers.0.self_attn.indexer.k_cache",
        "model.layers.1.self_attn.attn",
    ]
    nope, rope = staging["model.layers.10.self_attn.attn"]
    assert nope.shape == (5, 16, 4) and rope.shape == (5, 2, 16)
    assert staging["model.layers.11.self_attn.indexer.k_cache"].dtype == torch.uint8


def test_stage_layers_must_be_decode_layers():
    kinds = pst.decode_layer_kinds(4, lambda i: i == 0)
    good = {"model.layers.0.self_attn.indexer.k_cache": torch.zeros(1)}
    pst.check_stage_layers(good, kinds)
    with pytest.raises(ValueError, match="not a decode"):
        pst.check_stage_layers({"model.layers.1.self_attn.indexer.k_cache": 0}, kinds)
    with pytest.raises(ValueError, match="not a decode"):
        pst.check_stage_layers({"model.layers.0.self_attn.attn": torch.zeros(1)}, kinds)


def test_class_page_shapes_reads_one_shape_per_class():
    caches = {
        "a": (torch.zeros(3, 16, 4, dtype=torch.int32), torch.zeros(3, 2, 16)),
        "b": torch.zeros(3, 3, 4, 16, dtype=torch.uint8),
    }
    shapes = pst.class_page_shapes(caches)
    assert shapes["nope"] == ((16, 4), torch.int32)
    assert shapes["idx"] == ((3, 4, 16), torch.uint8)
    caches["c"] = (torch.zeros(3, 8, 4, dtype=torch.int32), torch.zeros(3, 2, 16))
    with pytest.raises(ValueError, match="differs"):
        pst.class_page_shapes(caches)


def test_leases_hand_out_and_reclaim_blocks():
    leases = pst.StagingLeases(5)
    a = leases.acquire("a", 3)
    assert a == (0, 1, 2) and leases.acquire("a", 3) == a
    assert leases.acquire("b", 3) is None
    assert leases.acquire("b", 2) == (3, 4) and leases.free_blocks == 0
    leases.release("a")
    assert leases.free_blocks == 3 and leases.get("a") is None
    assert leases.acquire("c", 3) == (0, 1, 2)
    with pytest.raises(ValueError, match="already leases"):
        leases.acquire("c", 2)


def test_plan_puts_the_mtp_layer_on_the_last_stage():
    kinds = pst.glm_decode_layer_kinds(_GLM52)
    plan = pex.build_plan(
        kinds,
        check.stage_ranges((18, 20, 20, 21)),
        stage_dcp=2,
        page_tokens=256,
        interleave=4,
        chunk_pages=8,
    )
    assert [len(m) for m in plan.mla] == [18, 20, 20, 21]
    assert [len(i) for i in plan.idx] == [6, 5, 5, 6]
    assert plan.mla[3][-1] == "model.layers.78.self_attn.attn"
    assert (plan.dst_dcp, plan.src_chunk_pages) == (8, 32)
    with pytest.raises(ValueError, match="held by stages"):
        pex.build_plan(
            kinds,
            check.stage_ranges((18, 20, 20, 20)),
            stage_dcp=2,
            page_tokens=256,
            interleave=4,
            chunk_pages=8,
        )


@pytest.mark.parametrize("n", [1, 4, 5, 31, 32, 63, 64, 65, 127, 255, 1000])
def test_host_exchange_fills_every_unit_like_the_identity_producer(n):
    assert check.run("small", n, (3, 3, 3, 4), 2, "host")["ok"]


@pytest.mark.parametrize("chunk_pages", [1, 3])
def test_chunk_size_does_not_change_the_bytes(chunk_pages):
    assert check.run("small", 700, (3, 3, 3, 4), chunk_pages, "host")["ok"]


def test_real_geometry_host_exchange():
    assert check.run("real", 4500, (2, 1, 1, 2), 2, "host")["ok"]


def test_a_misrouted_target_is_caught(monkeypatch):
    real = pex.chunk_token_index

    def rolled(plan, n, stage_rank, chunk):
        return np.roll(real(plan, n, stage_rank, chunk), 1, axis=0)

    monkeypatch.setattr(pex, "chunk_token_index", rolled)
    result = check.run("small", 300, (3, 3, 3, 4), 2, "host")
    assert not result["ok"] and result["mismatches"]


def test_device_exchange_on_eight_cpu_devices():
    env = dict(os.environ)
    env.update(
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    script = Path(check.__file__)
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "jax",
            "--tokens",
            "1,63,700,1000",
            "--chunk-pages",
            "3",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert proc.stdout.count('"ok": true') == 4


def _gloo_worker(rank, size, port, out):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size
    )
    send = (torch.arange(size * 3, dtype=torch.int32).reshape(size, 3) + 100 * rank,)
    (got,) = pex.host_all_to_all(send, None)
    out[rank] = got.tolist()
    dist.destroy_process_group()


def test_host_all_to_all_over_gloo():
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    manager = mp.Manager()
    out = manager.dict()
    mp.spawn(_gloo_worker, args=(4, port, out), nprocs=4, join=True)
    for rank in range(4):
        assert out[rank] == [
            [100 * j + 3 * rank + i for i in range(3)] for j in range(4)
        ]
