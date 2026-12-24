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
"""Unit tests for async scheduling & per-step host H2D caching (OPT-D3)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from vllm_torchtpu.layers.core import attention_metadata as am_mod
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilderContext,
    stage_block_table_uploads,
)
from vllm_torchtpu.models.vllm.glm_loop.config import TPUGlmLoopConfig
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer
from vllm_torchtpu.worker import cpu_pinning


@dataclass(frozen=True)
class _FakeDPMetadata:
    num_tokens_across_dp_cpu: torch.Tensor


def test_set_additional_forward_context_caches_dp_tokens_h2d(monkeypatch) -> None:
    TpuPlatform._dp_num_tokens_tpu_cache.clear()
    uploads: list[tuple[int, ...]] = []

    orig_to = torch.Tensor.to

    def fake_to(self, *args, **kwargs):
        if args and args[0] == "tpu":
            uploads.append(tuple(self.tolist()))
            return self.clone()
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fake_to)

    md1 = _FakeDPMetadata(torch.tensor([48, 48, 48, 48], dtype=torch.int32))
    md2 = _FakeDPMetadata(torch.tensor([48, 48, 48, 48], dtype=torch.int32))
    md3 = _FakeDPMetadata(torch.tensor([512, 512, 512, 512], dtype=torch.int32))

    TpuPlatform.set_additional_forward_context(dp_metadata=md1)
    TpuPlatform.set_additional_forward_context(dp_metadata=md2)
    TpuPlatform.set_additional_forward_context(dp_metadata=md3)
    TpuPlatform.set_additional_forward_context(dp_metadata=md2)

    assert uploads == [(48, 48, 48, 48), (512, 512, 512, 512)]
    assert md1.num_tokens_across_dp_cpu is md2.num_tokens_across_dp_cpu
    assert md3.num_tokens_across_dp_cpu.tolist() == [512, 512, 512, 512]
    TpuPlatform._dp_num_tokens_tpu_cache.clear()


def test_apply_async_token_substitution_caches_indices_by_default() -> None:
    runner = SimpleNamespace(
        _fast_token_substitution=False,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(
            next_tokens_tpu=torch.tensor([10, 11, 12, 13], dtype=torch.int32)
        ),
    )
    input_ids = torch.tensor([-1, -1, -1, -1], dtype=torch.int32)
    cur = np.array([0, 1, 2, 3], dtype=np.int32)
    pre = np.array([0, 1, 2, 3], dtype=np.int32)

    seen_cur: list[torch.Tensor] = []
    seen_pre: list[torch.Tensor] = []

    def fake_subst(ids, c_idx, p_idx, _next):
        seen_cur.append(c_idx)
        seen_pre.append(p_idx)
        return ids

    with patch(
        "vllm_torchtpu.runner.tpu_runner._substitute_placeholder_token",
        side_effect=fake_subst,
    ):
        TPUModelRunner._apply_async_token_substitution(runner, input_ids, cur, pre)
        TPUModelRunner._apply_async_token_substitution(runner, input_ids, cur, pre)
        # Change index pattern -> cache miss must upload fresh indices.
        cur2 = np.array([0, 2], dtype=np.int32)
        pre2 = np.array([0, 1], dtype=np.int32)
        TPUModelRunner._apply_async_token_substitution(runner, input_ids, cur2, pre2)

    assert seen_cur[0] is seen_cur[1]
    assert seen_pre[0] is seen_pre[1]
    assert seen_cur[2] is not seen_cur[0]
    assert seen_cur[2].tolist() == [0, 2, 1, 3]
    assert seen_pre[2].tolist() == [0, 1, -1, -1]


def _make_stage_runner(table_data: list[torch.Tensor]):
    block_tables = []
    for data in table_data:
        bt = MagicMock()
        bt.max_num_blocks_per_req = data.shape[1]
        bt.get_cpu_tensor.return_value = data
        block_tables.append(bt)

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _unified_kv_layout=True,
        pcp_manager=None,
        _unfenced_h2d_sources=[],
        _fenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(block_table=block_tables),
        attn_groups=[],
    )
    groups = []
    for gid, bt in enumerate(block_tables):
        builder = MagicMock()
        builder.kv_cache_group_id = gid
        builder.is_mamba_group = False
        builder._block_table_geometry.return_value = (bt, bt.max_num_blocks_per_req)
        groups.append(SimpleNamespace(metadata_builders=[builder]))
    runner.attn_groups = [groups]
    return runner


def test_stage_block_table_uploads_caches_unchanged_attention_tables(
    monkeypatch,
) -> None:
    bt0 = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
    bt1 = torch.tensor([[11, 12, 13, 14], [15, 16, 17, 18]], dtype=torch.int32)
    runner = _make_stage_runner([bt0, bt1])

    upload_calls = 0
    orig_upload = am_mod.stage_h2d_upload

    def counting_upload(r, host):
        nonlocal upload_calls
        upload_calls += 1
        return orig_upload(r, host)

    monkeypatch.setattr(am_mod, "stage_h2d_upload", counting_upload)

    def make_ctx(override=None):
        return AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([10, 20, 0, 0], dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
            position_ids_override=override,
        )

    # First real step: uploads and populates cache.
    ctx1 = make_ctx()
    stage_block_table_uploads(runner, ctx1, 4)
    assert upload_calls == 1
    assert len(runner._unfenced_h2d_sources) == 1

    # Second identical real step: cache hit skips H2D and recycles flat buffer.
    ctx2 = make_ctx()
    stage_block_table_uploads(runner, ctx2, 4)
    assert upload_calls == 1
    assert ctx2.staged_block_tables is ctx1.staged_block_tables
    assert len(runner._free_h2d_sources.get((32, torch.int32), [])) == 1

    # Mutate block table entry: cache miss uploads updated table.
    bt0[0, 3] = 99
    ctx3 = make_ctx()
    stage_block_table_uploads(runner, ctx3, 4)
    assert upload_calls == 2
    assert ctx3.staged_block_tables is not None
    assert int(ctx3.staged_block_tables[0][3].item()) == 99

    # Dummy run (position_ids_override != None) always bypasses cache for warmup.
    ctx_dummy = make_ctx(override=torch.zeros(4, dtype=torch.int32))
    stage_block_table_uploads(runner, ctx_dummy, 4)
    assert upload_calls == 3


def test_eagle3_host_uploads_reuse_unchanged_tensors() -> None:
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=8,
        _h2d_reuse={},
        requests={},
    )
    uploads: list[str] = []

    def upload_unless_unchanged(slot: str, host: torch.Tensor, non_blocking=True):
        key = (host.dtype, tuple(host.shape), host.numpy().tobytes())
        prev = runner._h2d_reuse.get(slot)
        if prev is not None and prev[0] == key:
            return prev[1]
        uploads.append(slot)
        dev = host.to(runner.device, non_blocking=non_blocking)
        runner._h2d_reuse[slot] = (key, dev, host)
        return dev

    runner._upload_unless_unchanged = upload_unless_unchanged
    proposer = object.__new__(Eagle3Proposer)
    proposer.runner = runner

    rows = np.arange(8, dtype=np.int64)
    ov1 = proposer._seed_overrides(None, [f"r{i}" for i in range(8)], 0, rows, set())
    ov2 = proposer._seed_overrides(None, [f"r{i}" for i in range(8)], 0, rows, set())
    assert ov1 is ov2
    assert uploads == ["eagle3_seed_overrides"]

    chunk = SimpleNamespace(
        num_reqs=8,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    li1 = proposer._chunk_loop_inputs(chunk, None)
    li2 = proposer._chunk_loop_inputs(chunk, None)
    assert li1.query_start_loc is li2.query_start_loc
    assert li1.request_distribution is li2.request_distribution
    assert uploads == [
        "eagle3_seed_overrides",
        "eagle3_loop_qsl",
        "eagle3_loop_req_dist",
    ]

    # Changing num_reqs triggers fresh uploads for both loop tensors.
    chunk_small = SimpleNamespace(
        num_reqs=4,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    li3 = proposer._chunk_loop_inputs(chunk_small, None)
    assert li3.request_distribution.tolist() == [4, 4, 4]
    assert len(uploads) == 5


def test_glm_loop_config_defaults_cpu_pinning_true() -> None:
    def make_cfg(additional_config: dict):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(loop_swa_window=128)
            ),
            additional_config=additional_config,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            speculative_config=SimpleNamespace(method="mtp"),
        )

    cfg_default = make_cfg({})
    TPUGlmLoopConfig.verify_and_update_config(cfg_default)
    assert cfg_default.additional_config[cpu_pinning.KEY] is True

    cfg_opt_out = make_cfg({cpu_pinning.KEY: False})
    TPUGlmLoopConfig.verify_and_update_config(cfg_opt_out)
    assert cfg_opt_out.additional_config[cpu_pinning.KEY] is False
