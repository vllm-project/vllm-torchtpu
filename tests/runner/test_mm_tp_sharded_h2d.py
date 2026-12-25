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
"""Unit tests for opt-in TP-sharded pixel H2D + ICI `all_gather` in
`mm_encoder_manager.rows_to_device` (`VLLM_TPU_MM_TP_SHARDED_H2D`)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed import parallel_state

from vllm_torchtpu.runner import mm_encoder_manager as mm


class _SimulatedTpCluster:
    """Simulates an N-rank TP collective group in-process so every rank's
    `rows_to_device` upload and `all_gather(dim=0)` can be verified bit-for-bit."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.uploaded_by_rank: list[list[tuple[tuple[int, ...], torch.dtype]]] = [
            [] for _ in range(world_size)
        ]
        self.all_gather_dtypes: list[torch.dtype] = []

    def run_rows_to_device(
        self,
        slices: mm.HostRowSlices,
        template: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run `rows_to_device` in lockstep across all `world_size` ranks."""
        chunk_shards: list[list[torch.Tensor]] = []
        rank_uploads: list[list[torch.Tensor]] = [[] for _ in range(self.world_size)]

        for rank in range(self.world_size):
            call_idx = 0

            def make_upload(r: int):
                def _upload(host: torch.Tensor) -> torch.Tensor:
                    assert host.is_contiguous()
                    return host.clone()

                return _upload

            class _CaptureGroup:
                world_size = self.world_size
                rank_in_group = rank

                def all_gather(self_grp, tensor: torch.Tensor, dim: int = 0):
                    nonlocal call_idx
                    assert dim == 0
                    while len(chunk_shards) <= call_idx:
                        chunk_shards.append([])
                    chunk_shards[call_idx].append(tensor.clone())
                    rank_uploads[self_grp.rank_in_group].append(tensor.clone())
                    call_idx += 1
                    return torch.cat([tensor] * self.world_size, dim=0)

            mm.rows_to_device(
                slices, template, make_upload(rank), tp_group=_CaptureGroup()
            )

        outputs: list[torch.Tensor] = []
        for rank in range(self.world_size):
            call_idx = 0

            def _record_upload(host: torch.Tensor, r: int = rank) -> torch.Tensor:
                assert host.is_contiguous()
                self.uploaded_by_rank[r].append((tuple(host.shape), host.dtype))
                return host.clone()

            class _ReplayGroup:
                world_size = self.world_size
                rank_in_group = rank

                def all_gather(self_grp, tensor: torch.Tensor, dim: int = 0):
                    nonlocal call_idx
                    assert dim == 0
                    if self_grp.rank_in_group == 0:
                        self.all_gather_dtypes.append(tensor.dtype)
                    gathered = torch.cat(chunk_shards[call_idx], dim=0)
                    call_idx += 1
                    return gathered

            out = mm.rows_to_device(
                slices, template, _record_upload, tp_group=_ReplayGroup()
            )
            outputs.append(out)
        return outputs


@pytest.mark.parametrize(
    ("budget_tokens", "item_rows"),
    [
        # Power-of-2 budgets (merge=2 -> patch rows = 4 * budget_tokens)
        (512, [1024, 512]),  # template=2048 -> chunk=1024 -> 128 rows/rank
        (1024, [2880]),  # 32f 720p tail chunk (720 tok): template=4096 -> 256/rank
        (2048, [8160]),  # 1080p image (2040 tok): template=8192 -> 512/rank
        (4096, [15840]),  # 128f 360p chunk 0/1 (3960 tok): template=16384 -> 1024/rank
        (4096, [14400]),  # 128f chunk 2 / 32f 720p chunks: template=16384 -> 1024/rank
    ],
)
def test_tp8_sharded_rows_to_device_bit_exact_uint8(
    budget_tokens: int, item_rows: list[int]
) -> None:
    """Across all 8 TP ranks and every power-of-2 budget/video-chunk size,
    sharded uint8 pixel upload (transported via zero-copy int8 view) matches
    unsharded `rows_to_device` bit-for-bit while uploading 1/8 rows per rank."""
    tp_size = 8
    cols = 16
    template_rows = budget_tokens * 4
    # Cover every uint8 byte value 0..255 (including >127 which wrap negative in int8).
    parts = tuple(
        torch.randint(
            0,
            256,
            (n, cols),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(budget_tokens + i),
        )
        for i, n in enumerate(item_rows)
    )
    slices = mm.HostRowSlices(parts)
    template = torch.empty((template_rows, cols), dtype=torch.uint8)

    expected = mm.rows_to_device(slices, template, torch.clone)

    cluster = _SimulatedTpCluster(world_size=tp_size)
    rank_outputs = cluster.run_rows_to_device(slices, template)

    assert len(rank_outputs) == tp_size
    for rank, got in enumerate(rank_outputs):
        assert got.dtype == torch.uint8
        assert got.shape == expected.shape
        assert torch.equal(got, expected), f"rank {rank} mismatch"

    # Verify collective dtype is int8 and each rank uploaded 1/8 chunk rows.
    assert cluster.all_gather_dtypes == [torch.int8] * mm.ROW_CHUNKS
    chunk_rows = -(-template_rows // mm.ROW_CHUNKS)
    expected_shard_shape = (chunk_rows // tp_size, cols)
    for rank in range(tp_size):
        # ROW_CHUNKS pixel shard uploads + 1 index table upload.
        pixel_uploads = cluster.uploaded_by_rank[rank][: mm.ROW_CHUNKS]
        assert pixel_uploads == [(expected_shard_shape, torch.int8)] * mm.ROW_CHUNKS


def test_tp8_sharded_rows_to_device_bfloat16_bit_exact() -> None:
    """Non-uint8 pixel tensors (e.g. bfloat16 when normalization is on host)
    shard directly without int8 cast and match unsharded bit-for-bit."""
    cols = 8
    gen = torch.Generator().manual_seed(7)
    pixels = torch.randn((30, cols), dtype=torch.bfloat16, generator=gen)
    slices = mm.HostRowSlices((pixels,))
    template = torch.empty((32, cols), dtype=torch.bfloat16)

    expected = mm.rows_to_device(slices, template, torch.clone)
    cluster = _SimulatedTpCluster(world_size=8)
    rank_outputs = cluster.run_rows_to_device(slices, template)

    assert cluster.all_gather_dtypes == [torch.bfloat16] * mm.ROW_CHUNKS
    for got in rank_outputs:
        assert torch.equal(got, expected)


def test_non_divisible_chunk_falls_back_without_all_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When chunk rows do not divide by tp_size, all ranks fall back cleanly
    to full upload with zero collectives and log warning_once."""
    pixels = torch.arange(8 * 4, dtype=torch.uint8).reshape(8, 4)
    slices = mm.HostRowSlices((pixels,))
    # template_rows=10 -> ROW_CHUNKS=2 -> size=5, 5 % 8 != 0.
    template = torch.empty((10, 4), dtype=torch.uint8)

    all_gather_called = False
    warnings: list[str] = []
    monkeypatch.setattr(
        mm.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )

    class _GuardGroup:
        world_size = 8
        rank_in_group = 0

        def all_gather(self, tensor, dim=0):
            nonlocal all_gather_called
            all_gather_called = True
            return tensor

    got = mm.rows_to_device(slices, template, torch.clone, tp_group=_GuardGroup())
    expected = mm.rows_to_device(slices, template, torch.clone)
    assert not all_gather_called
    assert len(warnings) >= 1
    assert "not divisible" in warnings[0]
    assert torch.equal(got, expected)


@pytest.mark.parametrize(
    ("env_val", "use_dp", "tp_mode", "mp_init", "tp_size", "want_enabled"),
    [
        (None, False, "weights", True, 8, False),  # unset -> default off
        ("0", False, "weights", True, 8, False),  # explicit off
        ("1", False, "weights", True, 8, True),  # enabled TP=8 weights
        ("1", True, "weights", True, 8, False),  # disabled under use_dp
        ("1", False, "data", True, 8, False),  # disabled under encoder-DP
        ("1", False, "weights", False, 8, False),  # MP not initialized
        ("1", False, "weights", True, 1, False),  # TP=1 no-op
    ],
)
def test_pixel_h2d_tp_group_gating_is_rank_invariant(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str | None,
    use_dp: bool,
    tp_mode: str,
    mp_init: bool,
    tp_size: int,
    want_enabled: bool,
) -> None:
    if env_val is None:
        monkeypatch.delenv("VLLM_TPU_MM_TP_SHARDED_H2D", raising=False)
    else:
        monkeypatch.setenv("VLLM_TPU_MM_TP_SHARDED_H2D", env_val)
    fake_group = SimpleNamespace(world_size=tp_size, rank_in_group=0)
    monkeypatch.setattr(
        parallel_state, "model_parallel_is_initialized", lambda: mp_init
    )
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: fake_group)

    mgr = object.__new__(mm.MMEncoderManager)
    mgr.use_dp = use_dp
    mgr.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(mm_encoder_tp_mode=tp_mode)
        )
    )
    got = mgr._pixel_h2d_tp_group()
    assert (got is fake_group) is want_enabled


def test_pad_to_template_passes_tp_group_during_warmup_and_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When VLLM_TPU_MM_TP_SHARDED_H2D=1, `_pad_to_template` (used by both
    `_capture_budget_graph` warmup and `_run_budget_graph` serving) routes
    `HostRowSlices` through sharded `rows_to_device`; when off (default), calls
    `rows_to_device` with the exact 3-arg signature."""
    fake_group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        all_gather=lambda t, dim=0: torch.cat([t] * 4, dim=dim),
    )
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: fake_group)

    mgr = object.__new__(mm.MMEncoderManager)
    mgr.device = torch.device("cpu")
    mgr.use_dp = False
    mgr.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(mm_encoder_tp_mode="weights")
        )
    )
    mgr.upload = torch.clone
    mgr.config = SimpleNamespace(padding_logics={})
    mgr.budget_templates = {
        "default": {8: {"pixel_values": torch.empty((16, 4), dtype=torch.uint8)}}
    }

    calls: list[tuple[tuple, dict]] = []
    orig_rows_to_device = mm.rows_to_device

    def spy_rows_to_device(*args, **kwargs):
        calls.append((args, kwargs))
        return orig_rows_to_device(*args, **kwargs)

    monkeypatch.setattr(mm, "rows_to_device", spy_rows_to_device)
    slices = mm.HostRowSlices((torch.ones((16, 4), dtype=torch.uint8),))

    # Default off -> 3-arg call, no tp_group kwarg.
    monkeypatch.delenv("VLLM_TPU_MM_TP_SHARDED_H2D", raising=False)
    mgr._pad_to_template({"pixel_values": slices}, budget=8)
    assert len(calls) == 1 and calls[0][1] == {}

    # Opt-in on -> passes tp_group so warmup + serving compile identical graph.
    monkeypatch.setenv("VLLM_TPU_MM_TP_SHARDED_H2D", "1")
    mgr._pad_to_template({"pixel_values": slices}, budget=8)
    assert len(calls) == 2 and calls[1][1] == {"tp_group": fake_group}
