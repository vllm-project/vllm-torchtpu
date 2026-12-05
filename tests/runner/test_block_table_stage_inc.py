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
"""CPU unit tests for VLLM_TPU_BLOCK_TABLE_STAGE_INC (layers/core/attention_metadata.py).

The two STAGE_INC cases are hhb -dev 627db43b6d's
test_block_table_stage_inc_full_incremental_reuse_and_check and
test_block_table_stage_inc_qwen4_exp_metadata_and_fenced_h2d
(tests/runner/test_oxpd_host_opts.py) verbatim. The flag test is that file's
test_all_four_flags_default_off_and_compile_ignored restricted to these two keys.
test_inc_upload_marks_each_h2d_once is RBPAR's: this tree keeps the private
branch's carried-chunk FENCE_SKIP (runner/l6_fskip.py), which counts every
staged host-to-device upload in l6_fskip.S.n, so each BT-INC upload must be
counted exactly once on both upload paths.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.core import attention_metadata as am
from vllm_torchtpu.runner import l6_fskip
from vllm_torchtpu.runner.vllm_v1.worker.block_table import BlockTable

_QM = "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata"
_QENVS = "vllm_torchtpu.models.qwen4_exp.experimental.envs"
# Class attributes the BT-INC dirty-row patch
# (attention_metadata._install_block_table_dirty_tracking) and the qwen4_exp
# _install_block_table_version patch replace or add.
_BT_ATTRS = (
    "append_row",
    "add_row",
    "clear_row",
    "move_row",
    "swap_row",
    "clear",
    "_q38_dirty_patch",
    "_tpu_version_patch",
)


@pytest.fixture(autouse=True)
def _restore_process_state():
    """Undo every process-wide change these tests make, so none leaks into the
    test files that run after this one in the same pytest process:

    - the BlockTable class patches (dirty-row tracking, installed by
      `_pack_and_upload_inc`; the qwen4_exp per-table version bump) on the
      vendored and the upstream class;
    - envs module attributes: `monkeypatch.setattr(envs_module, name, ...)` on
      a module with a lazy `__getattr__` records the computed value as the old
      one, and its undo then sets a real module attribute that shadows the
      environment for the rest of the process;
    - module state mutated in place (`am._STAGE_INC_STATS`, the qwen4_exp
      `_BLOCK_TABLE_VERSION` counter).

    Autouse and independent of `monkeypatch`, so it is set up before and torn
    down after monkeypatch's own undo.
    """
    classes: list[Any] = [BlockTable]
    try:
        from vllm.v1.worker.block_table import BlockTable as UpstreamBlockTable

        classes.append(UpstreamBlockTable)
    except ImportError:
        pass
    saved_cls = [
        (cls, {n: cls.__dict__[n] for n in _BT_ATTRS if n in cls.__dict__})
        for cls in classes
    ]

    def env_snapshot(mod: Any) -> dict[str, Any]:
        if mod is None:
            return {}
        return {n: vars(mod)[n] for n in mod.environment_variables if n in vars(mod)}

    saved_env = {
        envs.__name__: env_snapshot(envs),
        _QENVS: env_snapshot(sys.modules.get(_QENVS)),
    }
    stats = dict(am._STAGE_INC_STATS)
    qm = sys.modules.get(_QM)
    version = list(qm._BLOCK_TABLE_VERSION) if qm is not None else [0]

    yield

    for cls, saved in saved_cls:
        for n in _BT_ATTRS:
            if n in saved:
                setattr(cls, n, saved[n])
            elif n in cls.__dict__:
                delattr(cls, n)
    for name, saved in saved_env.items():
        mod = sys.modules.get(name)
        if mod is None:
            continue
        for n in mod.environment_variables:
            if n in saved:
                setattr(mod, n, saved[n])
            elif n in vars(mod):
                delattr(mod, n)
    am._STAGE_INC_STATS.clear()
    am._STAGE_INC_STATS.update(stats)
    qm = sys.modules.get(_QM)
    if qm is not None:
        qm._BLOCK_TABLE_VERSION[:] = version


def test_flag_default_off_and_compile_ignored(monkeypatch):
    for var in (
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC",
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK",
    ):
        monkeypatch.delenv(var, raising=False)
        assert var in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC is False
    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK == 0


def test_block_table_stage_inc_full_incremental_reuse_and_check(monkeypatch):
    monkeypatch.setattr(am, "_STAGE_INC", True)
    monkeypatch.setattr(am, "_STAGE_INC_CHECK", [5])
    uploads: list[torch.Tensor] = []

    def fake_upload(runner, flat: torch.Tensor):
        copy = flat.clone()
        uploads.append(copy)
        return copy

    monkeypatch.setattr(am, "_inc_upload", fake_upload)

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=4,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=1,
    )
    bt.add_row([1, 2], 0)
    bt.add_row([3], 1)

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        pcp_manager=None,
    )
    ctx = SimpleNamespace(
        position_ids_override=None,
        start_index=0,
        num_reqs=2,
    )
    entries = [(0, bt, 4)]

    # 1. First pack: full pack + upload; seeds _block_table_stage_prev on reuse.
    out1 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k1", upload_reuse=True
    )
    assert len(uploads) == 1
    assert out1[:8].tolist() == [1, 2, 0, 0, 3, 0, 0, 0]
    assert runner._block_table_stage_prev[2] is out1
    assert runner._block_table_stage_prev[3] == "k1"

    # 2. No mutations: incremental pack reuses previous device tensor with 0 uploads.
    out2 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k2", upload_reuse=True
    )
    assert len(uploads) == 1
    assert out2 is out1
    assert runner._block_table_stage_prev[3] == "k2"

    # 3. Mutate row 1 via append_row: incremental pack updates only dirty row
    #    and refreshes _block_table_stage_prev with None host snapshot.
    bt.append_row([4, 5], 1)
    out3 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k3", upload_reuse=True
    )
    assert len(uploads) == 2
    assert out3[:8].tolist() == [1, 2, 0, 0, 3, 4, 5, 0]
    assert runner._block_table_stage_prev[1] is None
    assert runner._block_table_stage_prev[2] is out3
    assert runner._block_table_stage_prev[3] == "k3"

    # 4. clear() forces full pack fallback.
    bt.clear()
    out4 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k4", upload_reuse=True
    )
    assert len(uploads) == 3
    assert out4[:8].tolist() == [0] * 8
    assert runner._block_table_stage_prev[3] == "k4"

    # 5. Bypassing BlockTable methods triggers _STAGE_INC_CHECK failure.
    bt.get_cpu_tensor()[0, 0] = 99
    with pytest.raises(RuntimeError, match="BT-INC"):
        am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)


def test_block_table_stage_inc_qwen4_exp_metadata_and_fenced_h2d(monkeypatch):
    qm = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata"
    )

    monkeypatch.setattr(am, "_STAGE_INC", True)
    monkeypatch.setattr(am, "_STAGE_INC_CHECK", [5])
    monkeypatch.setattr(am, "PIN_MEMORY", False)
    monkeypatch.setattr(
        qm.envs, "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE", True, raising=False
    )
    monkeypatch.setattr(
        qm.envs, "VLLM_TPU_BLOCK_TABLE_PACK_DELTA", False, raising=False
    )
    monkeypatch.setattr(qm.envs, "VLLM_TPU_STAGE_ENTRIES_CACHE", False, raising=False)
    monkeypatch.setattr(qm.envs, "VLLM_TPU_STEADY_METADATA_REUSE", False, raising=False)
    qm._install_block_table_version()

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=4,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=1,
    )
    bt.add_row([10, 11], 0)
    bt.add_row([20], 1)

    builder = SimpleNamespace(
        kv_cache_group_id=0,
        is_mamba_group=False,
        _block_table_geometry=lambda _ctx: (bt, 4),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        pcp_manager=None,
        _unified_kv_layout=False,
        attn_groups=[[SimpleNamespace(metadata_builders=[builder])]],
        input_batch=object(),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
    )

    walk_calls: list[tuple[torch.Tensor, object]] = []

    def fake_walk(
        _runner,
        _ctx,
        _entries,
        _entry_builders,
        _num_reqs_padded,
        _table_geom,
        staged_dev,
        reused_key=None,
        _stage_key=None,
    ):
        walk_calls.append((staged_dev, reused_key))

    monkeypatch.setattr(qm, "_issue_walk_products", fake_walk)

    stats_before = dict(am._STAGE_INC_STATS)
    ctx = SimpleNamespace(
        position_ids_override=None,
        start_index=0,
        num_reqs=2,
        use_max_model_len=False,
        mamba_ckpt_window=1,
    )

    # 1. Initial call: full pack via per-walk H2D source (distinct from CPU mirror).
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 1
    host_buf_1 = runner._unfenced_h2d_sources[0][0]
    assert host_buf_1.data_ptr() != runner._block_table_stage_cpu.data_ptr()
    assert walk_calls[-1][0][:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert walk_calls[-1][1] is None
    assert am._STAGE_INC_STATS["full"] == stats_before["full"] + 1

    # 2. Unchanged step: hits UPLOAD_REUSE fast path (no new H2D, reused_key set).
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 1
    assert walk_calls[-1][0] is walk_calls[-2][0]
    assert walk_calls[-1][1] is not None

    # 3. Mutate row 1: hits incremental pack without touching host_buf_1.
    bt.append_row([21, 22], 1)
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 2
    assert host_buf_1[:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert walk_calls[-1][0][:8].tolist() == [10, 11, 0, 0, 20, 21, 22, 0]
    assert walk_calls[-1][1] is None
    assert am._STAGE_INC_STATS["inc"] == stats_before["inc"] + 1

    # 4. Next unchanged step: UPLOAD_REUSE stays active after incremental pack.
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 2
    assert walk_calls[-1][0] is walk_calls[-2][0]
    assert walk_calls[-1][1] is not None


def test_inc_upload_marks_each_h2d_once(monkeypatch):
    monkeypatch.setattr(am, "PIN_MEMORY", False)
    l6_fskip._reset_for_tests()
    flat = torch.arange(8, dtype=torch.int32)

    # 1. No fence tracking on the runner: a direct async .to(); one mark.
    runner = SimpleNamespace(device=torch.device("cpu"))
    out = am._inc_upload(runner, flat)
    assert out.tolist() == list(range(8))
    assert l6_fskip.S.n == 1

    # 2. Fence tracking: the mirror is copied into a recycled per-walk source
    #    and staged through stage_h2d_upload, which marks it; one mark, not two.
    runner2 = SimpleNamespace(
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
    )
    out2 = am._inc_upload(runner2, flat)
    assert out2.tolist() == list(range(8))
    assert l6_fskip.S.n == 2
    assert len(runner2._unfenced_h2d_sources) == 1
    assert runner2._unfenced_h2d_sources[0][0].data_ptr() != flat.data_ptr()
    l6_fskip._reset_for_tests()
