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
"""Muse Spark's data-parallel NaViT over a real TPU all-gather (8 ranks, one host).

`_run_dp_sharded_navit` assigns images to ranks, pads each rank's output to the
largest, gathers, and restores input order. Three images over eight ranks give
one rank that encodes without padding, two that encode and pad, and five idle
ranks. Every rank compares the result with the tower run on each image alone.
The multichip lane's other tests launch eight ranks too, so all of them share
the topology that TorchTPU caches in the pytest process.

Workers run with TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false, as
serving does, where an eager all-gather after rank-divergent work needs the
synchronization around it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest
import torch

from tests.distributed.tpu_test_utils import (
    launch_torchrun_workers,
    read_worker_results,
    run_torchrun_worker,
    torchrun_worker_env,
)

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[3]
WORLD_SIZE = 8
# 4, 12 and 8 tokens after 2x2 patches and 2x2 merging.
IMAGE_SHAPES = ((3, 8, 8), (3, 8, 24), (3, 8, 16))
# Stays under Buildkite's multichip lane pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


def _check(rank: int) -> dict[str, object]:
    from torch import nn
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.distributed.parallel_state import initialize_model_parallel
    from vllm.model_executor.models.vision import get_load_balance_assignment
    from vllm.models.muse_spark.common import vision as upstream_vision
    from vllm.utils.torch_utils import set_default_torch_dtype

    from tests.models.vllm.muse_spark_test_utils import vision_config
    from vllm_torchtpu.models.vllm.muse_spark.multimodal import (
        MuseSparkForConditionalGeneration,
    )
    from vllm_torchtpu.models.vllm.muse_spark.vision import NaViT

    # Data-parallel encoding keeps every tower layer whole on each rank.
    upstream_vision.is_vit_use_data_parallel = lambda *args: True
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
        with set_default_torch_dtype(torch.bfloat16):
            tower = NaViT(
                vision_config(), projector_hidden_size=48, max_num_image_tokens=64
            )
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in tower.parameters():
            parameter.normal_(0, 0.15)
    for module in tower.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(module)

    model = MuseSparkForConditionalGeneration.__new__(MuseSparkForConditionalGeneration)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.vision_tower = tower.to("tpu")
    model._patch_height = model._patch_width = 2
    model._patch_temporal = model._downsample_factor = 2
    model._vision_forward_patches = 0

    generator = torch.Generator().manual_seed(7)
    images = [torch.randn(shape, generator=generator) for shape in IMAGE_SHAPES]
    counts = [model._get_patch_count(image) for image in images]
    _, rank_images, rank_tokens = get_load_balance_assignment(counts, WORLD_SIZE)
    images = [image.to("tpu") for image in images]

    group = parallel_state.get_tp_group()
    gathers = []
    all_gather = group.all_gather

    def record(x, dim=-1):
        gathers.append(list(x.shape))
        return all_gather(x, dim=dim)

    group.all_gather = record
    with torch.inference_mode():
        expected = [tower([image]).cpu() for image in images]
        actual = model._run_dp_sharded_navit(images).cpu()

    return {
        "counts": counts,
        "rank_images": rank_images,
        "rank_tokens": rank_tokens,
        "shape": list(actual.shape),
        "gathers": gathers,
        "max_abs_diff": [
            float((got.float() - want.float()).abs().max())
            for got, want in zip(actual.split(counts), expected, strict=True)
        ],
    }


def test_dp_sharded_navit_gathers_every_rank_in_input_order(tmp_path: Path) -> None:
    result_dir = tmp_path / "muse_dp_navit"
    result_dir.mkdir()
    env = torchrun_worker_env(WORLD_SIZE)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(REPO_ROOT)
    )
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=env,
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    for result in read_worker_results(result_dir, WORLD_SIZE, completed):
        check = result["check"]
        assert check["counts"] == [4, 12, 8], result
        # The 12-token image fills rank 0, ranks 1 and 2 pad, the rest idle.
        assert check["rank_images"] == [1, 1, 1, 0, 0, 0, 0, 0], result
        assert check["rank_tokens"] == [12, 8, 4, 0, 0, 0, 0, 0], result
        assert check["shape"][0] == 24, result
        # One all-gather of every rank's output padded to the largest (12).
        assert [rows for rows, _ in check["gathers"]] == [12], result
        assert check["max_abs_diff"] == [0.0, 0.0, 0.0], result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        run_torchrun_worker(args.result_dir, _check)
