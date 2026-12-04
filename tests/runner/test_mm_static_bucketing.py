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
"""Runner tests for static bucketed MM merges coexisting with row handles."""

from types import SimpleNamespace

import numpy as np
import torch

from vllm_torchtpu.models.vllm.multimodal_utils import StaticBucketedMMEmbeddings
from vllm_torchtpu.runner.mm_encoder_manager import MMEncoderManager
from vllm_torchtpu.runner.mm_encoder_rows import EncoderEmbeds, EncoderRows
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_mm_runner(cache: dict[str, object]) -> TPUModelRunner:
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.is_multimodal_pruning_enabled = False
    runner.uses_mrope = False
    runner.supports_mm_inputs = True
    runner.device = torch.device("cpu")
    runner.max_num_tokens = 16
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner._free_h2d_sources = {}
    runner.input_batch = SimpleNamespace(req_ids=["r0"])
    runner.requests = {
        "r0": SimpleNamespace(
            num_computed_tokens=0,
            mm_features=[
                SimpleNamespace(
                    identifier="mm0",
                    mm_position=SimpleNamespace(offset=1, length=3, is_embed=None),
                )
            ],
        )
    }
    runner._get_encoder_output_from_cache = lambda key: cache.get(key)  # type: ignore[method-assign]
    return runner


def test_gather_mm_embed_entries_falls_back_on_encoder_rows():
    """Layout-free `EncoderRows` handles must bypass static bucketing."""
    source = torch.randn(6, 4)
    rows = EncoderRows(source, np.arange(0, 3, dtype=np.int64))
    runner = _make_mm_runner({"mm0": rows})
    sched_out = SimpleNamespace(
        total_num_scheduled_tokens=6, num_scheduled_tokens={"r0": 6}
    )
    entries, is_mm = runner._gather_mm_embed_entries(sched_out)
    assert entries is None and is_mm is None


def test_gather_mm_embed_entries_short_circuits_when_layout_free():
    """When MMEncoderManager.layout_free is True, bail out before touching cache."""
    runner = _make_mm_runner({})
    manager = MMEncoderManager.__new__(MMEncoderManager)
    manager.layout_free = True
    runner.encoder_cudagraph_manager = manager
    runner._get_encoder_output_from_cache = lambda _k: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("should not touch encoder cache when layout_free is enabled")
    )
    sched_out = SimpleNamespace(
        total_num_scheduled_tokens=6, num_scheduled_tokens={"r0": 6}
    )
    entries, is_mm = runner._gather_mm_embed_entries(sched_out)
    assert entries is None and is_mm is None


def test_gather_mm_embed_entries_and_build_buckets_for_tensors():
    frames = [torch.randn(5, 4) for _ in range(3)]
    runner = _make_mm_runner({"mm0": frames[0], "mm1": frames[1], "mm2": frames[2]})
    runner.requests = {
        "r0": SimpleNamespace(
            num_computed_tokens=0,
            mm_features=[
                SimpleNamespace(
                    identifier="mm0",
                    mm_position=SimpleNamespace(offset=0, length=5, is_embed=None),
                ),
                SimpleNamespace(
                    identifier="mm1",
                    mm_position=SimpleNamespace(offset=5, length=5, is_embed=None),
                ),
                SimpleNamespace(
                    identifier="mm2",
                    mm_position=SimpleNamespace(offset=10, length=5, is_embed=None),
                ),
            ],
        )
    }
    sched_out = SimpleNamespace(
        total_num_scheduled_tokens=16, num_scheduled_tokens={"r0": 16}
    )
    entries, is_mm = runner._gather_mm_embed_entries(sched_out)
    assert entries is not None and is_mm is not None
    assert len(entries) == 3
    assert int(is_mm.sum().item()) == 15

    bucketed = runner._build_static_bucketed_mm_embeds(entries, 2, 13, padded_len=16)
    assert isinstance(bucketed, StaticBucketedMMEmbeddings)
    assert len(bucketed.groups) == 1
    tensors, idx_cpu, mask_cpu = bucketed.groups[0]
    assert len(tensors) == 4  # 3 real frames padded up to power-of-2 bucket size 4
    assert idx_cpu.shape == (16,) and mask_cpu.shape == (16,)
    assert int(mask_cpu.sum().item()) == 11


def test_get_model_inputs_preserves_static_bucketed_and_gathers_row_handles():
    captured = {}

    class _FakeModel:
        def embed_input_ids(
            self, input_ids, multimodal_embeddings=None, is_multimodal=None
        ):
            captured["embeds"] = multimodal_embeddings
            captured["mask"] = is_multimodal
            return torch.zeros(input_ids.shape[0], 4)

    runner = _make_mm_runner({})
    runner.model = _FakeModel()  # type: ignore[assignment]
    ids = torch.zeros(8, dtype=torch.int32)
    mask = torch.zeros(6, dtype=torch.bool)
    mask[1:4] = True

    frame = torch.randn(3, 4)
    idx_cpu = torch.zeros(8, dtype=torch.int64)
    mask_cpu = torch.zeros(8, dtype=torch.bool)
    mask_cpu[1:4] = True
    bucketed = StaticBucketedMMEmbeddings([([frame], idx_cpu, mask_cpu)])
    runner._get_model_inputs(ids, (bucketed, mask))
    assert captured["embeds"] is bucketed
    assert len(runner._unfenced_h2d_sources) == 2

    source = torch.randn(6, 4)
    row_embeds = EncoderEmbeds([EncoderRows(source, np.arange(0, 3, dtype=np.int64))])
    runner._get_model_inputs(ids, ([row_embeds], mask))
    assert isinstance(captured["embeds"], list)
    assert isinstance(captured["embeds"][0], torch.Tensor)
    assert captured["embeds"][0].shape == (8, 4)
    assert torch.equal(captured["embeds"][0][:3], source[:3])
