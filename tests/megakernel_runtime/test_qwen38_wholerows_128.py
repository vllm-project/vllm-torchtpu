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
"""Unit tests for Qwen3.8 `wholerows=128` bucket routing and B<=64 invariance."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.megakernel.wholestep import qsa_full_c
from vllm_torchtpu.megakernel_runtime import qwen38_driver as qdrv
from vllm_torchtpu.megakernel_runtime import qwen38_segment_call as qsc
from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc


def test_wholerows_128_constants_and_union_stats_capacity():
    assert qdrv.WHOLE_MAX_ROWS == 128
    assert qdrv.DEFAULT_BUCKETS == (4, 8, 16, 24, 32, 48, 64, 96, 128)
    assert qsa_full_c.UNION_STATS_REQS == 32


def test_segment_and_head_tiles_b_le_64_unchanged_and_b96_b128_vmem_cuts(monkeypatch):
    """Verify segment_tiles and head_segment_tiles stay 100% unchanged for B<=64
    while B=96 and B=128 enable VMEM cuts and (6, 3) PIPE_EP rings."""
    monkeypatch.delenv("VLLM_TPU_MK_VMEM_CUTS", raising=False)
    monkeypatch.setattr(qsc, "DEFAULT_HIER", 2)
    monkeypatch.setattr(qsc, "DEFAULT_RINGS", None)
    monkeypatch.setattr(qsc, "PIPE_EP", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_AR_HIER_SMALL", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_GDN_CKPT_OVERLAP", True, raising=False)

    expected_seg_b_le_64 = {
        4: (12, 10),
        8: (12, 10),
        16: (12, 10),
        24: (6, 10),
        32: (6, 10),
        48: (6, 10),
        64: (6, 6),
    }
    for b, rings in expected_seg_b_le_64.items():
        ts = qsc.segment_tiles(b)
        assert (ts.nbe, ts.nbd, ts.hier, ts.vmem_mib) == (*rings, 2, 62), (b, ts)
        assert (ts.hbm_io, ts.io_chunk, ts.acc_fit, ts.lean_scratch) == (
            False,
            0,
            False,
            False,
        ), (b, ts)
        th = wsc.head_segment_tiles(b)
        want_hier = 1 if b <= 8 else 2
        assert (th.nbe, th.nbd, th.hier, th.vmem_mib) == (*rings, want_hier, 62)
        assert (th.hbm_io, th.io_chunk, th.acc_fit, th.lean_scratch) == (
            False,
            0,
            False,
            False,
        )

    for b in (96, 128):
        for t, is_head in (
            (qsc.segment_tiles(b), False),
            (wsc.head_segment_tiles(b), True),
        ):
            assert (t.nbe, t.nbd, t.hier, t.vmem_mib) == (6, 3, 2, 64), (b, t)
            assert (t.hbm_io, t.io_chunk, t.acc_fit, t.lean_scratch) == (
                True,
                16,
                True,
                True,
            ), (b, t)
            assert t.block("moe").pipe_ep is True
            if is_head:
                assert t.rel_fetch is True
                assert t.block("moe").topk_lanes is True
                assert t.block("gdn").ckpt_overlap is True


def test_b_le_64_tiles_unchanged_and_b96_b128_vmem_cuts_configured(monkeypatch):
    """Verify B<=64 Tiles and options match the frozen baseline bit-for-bit,
    while B=96 and B=128 enable VMEM cuts, rel_fetch, topk_lanes, and PIPE_EP rings."""
    monkeypatch.delenv("VLLM_TPU_MK_VMEM_CUTS", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_TILES", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_RINGS", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_HIER", raising=False)
    monkeypatch.setenv("VLLM_TPU_MK_GDN_HM", "1")

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 2, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_AR_FLAT_ROWS", 4, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_AR_HIER_SMALL", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_BUCKET_TUNE", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_GDN_CKPT_OVERLAP", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_QSA_XMERGE", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_SKIP_IDLE", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_QSA_UNION_SPLIT", 4, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_QSA_XREQ_PREFETCH", 2, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_QSA_XREQ_STREAM_ROWS", 0, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_EXPERT_COPIES", 0, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ROW_BUCKET", False, raising=False)

    monkeypatch.setattr(wsc, "UNION_ATTN", True)
    monkeypatch.setattr(wsc, "LOOP_REQUESTS", True)
    monkeypatch.setattr(wsc, "SHARD_INDEX", True)
    monkeypatch.setattr(wsc, "UNION_PHYS", True)
    monkeypatch.setattr(wsc, "KEY_SLOTS", wsc.KEY_SLOTS_AUTO)
    monkeypatch.setattr(wsc, "KEY_LANES", 128)

    # Exact frozen baseline expectations for B <= 64 under c32 DCP=2 serving env:
    expected_b_le_64 = {
        4: dict(
            nbe=12,
            nbd=10,
            hier=0,
            vmem_mib=64,
            hbm_io=False,
            io_chunk=0,
            acc_fit=True,
            lean_scratch=True,
            key_slots=4,
            usplit=None,
        ),
        8: dict(
            nbe=12,
            nbd=10,
            hier=1,
            vmem_mib=64,
            hbm_io=False,
            io_chunk=0,
            acc_fit=True,
            lean_scratch=True,
            key_slots=4,
            usplit=None,
        ),
        16: dict(
            nbe=12,
            nbd=10,
            hier=2,
            vmem_mib=64,
            hbm_io=True,
            io_chunk=16,
            acc_fit=True,
            lean_scratch=True,
            key_slots=4,
            usplit=None,
        ),
        24: dict(
            nbe=9,
            nbd=8,
            hier=2,
            vmem_mib=64,
            hbm_io=True,
            io_chunk=16,
            acc_fit=True,
            lean_scratch=True,
            key_slots=6,
            usplit=None,
        ),
        32: dict(
            nbe=9,
            nbd=8,
            hier=2,
            vmem_mib=64,
            hbm_io=False,
            io_chunk=0,
            acc_fit=True,
            lean_scratch=True,
            key_slots=6,
            usplit=4,
        ),
        48: dict(
            nbe=9,
            nbd=4,
            hier=2,
            vmem_mib=64,
            hbm_io=True,
            io_chunk=0,
            acc_fit=True,
            lean_scratch=True,
            key_slots=6,
            usplit=4,
        ),
        64: dict(
            nbe=9,
            nbd=4,
            hier=2,
            vmem_mib=64,
            hbm_io=True,
            io_chunk=0,
            acc_fit=True,
            lean_scratch=True,
            key_slots=6,
            usplit=4,
        ),
    }

    for b, exp in expected_b_le_64.items():
        t = wsc.wholestep_tiles(b, max_groups=65536, flat_rows=4)
        assert (t.nbe, t.nbd, t.hier, t.vmem_mib) == (
            exp["nbe"],
            exp["nbd"],
            exp["hier"],
            exp["vmem_mib"],
        ), (b, t)
        assert (t.hbm_io, t.io_chunk, t.acc_fit, t.lean_scratch) == (
            exp["hbm_io"],
            exp["io_chunk"],
            exp["acc_fit"],
            exp["lean_scratch"],
        ), (b, t)
        assert t.rel_fetch is True
        assert t.block("moe").topk_lanes is True
        assert t.block("moe").pipe_ep is True
        assert t.block("gdn").ckpt_overlap is True
        assert t.block("gdn").gdn_head_major is True
        assert wsc.key_slots_for(b, mp=4) == exp["key_slots"]
        assert wsc.xreq_prefetch_for(b) == 2
        assert wsc.main_call_options(b).get("union_split") == exp["usplit"]

    # B=96 and B=128 under c32 DCP=2 serving env:
    for b, want_rings, want_kslots, want_gbufs in (
        (96, (6, 3), 4, 3),
        (128, (4, 3), 3, 2),
    ):
        t = wsc.wholestep_tiles(b, max_groups=65536, flat_rows=4)
        assert (t.nbe, t.nbd) == want_rings, (b, t)
        assert t.vmem_mib == 64
        assert t.hbm_io is True
        assert t.io_chunk == 16
        assert t.acc_fit is True
        assert t.lean_scratch is True
        assert t.rel_fetch is True
        assert t.block("moe").topk_lanes is True
        assert t.block("moe").pipe_ep is True
        assert t.block("gdn").gdn_bufs == want_gbufs
        assert wsc.key_slots_for(b, mp=4) == want_kslots
        assert wsc.xreq_prefetch_for(b) == 2
        assert wsc.main_call_options(b).get("union_split") == 4

    # Under DCP=1 (and T=4 MK draft), B=96 and B=128 still receive VMEM cuts:
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 1, raising=False)
    for b in (96, 128):
        t_dcp1 = wsc.wholestep_tiles(b, max_groups=65536, flat_rows=4)
        assert (
            t_dcp1.vmem_mib == 64
            and t_dcp1.hbm_io
            and t_dcp1.acc_fit
            and t_dcp1.lean_scratch
        )


@pytest.mark.parametrize("lean", [False, True])
def test_driver_routes_b96_and_b128_to_whole_when_wholerows_128(monkeypatch, lean):
    """With wholerows=128, uniform verify steps at b96 (24 reqs) and b128 (32 reqs)
    route to whole_program; with wholerows=64, they continue to route to stock."""
    monkeypatch.setattr(envs, "VLLM_TPU_MK_TRYFWD_LEAN", lean, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ALLOW_FALLBACK", False, raising=False)

    def _make_driver(whole_max_rows: int):
        calls = []
        drv = object.__new__(qdrv.Qwen38SegmentDriver)
        drv.__dict__.update(
            buckets=qdrv.DEFAULT_BUCKETS,
            whole=True,
            whole_max_rows=whole_max_rows,
            whole_above="stock",
            whole_cap=262144,
            whole_dry=False,
            whole_program=lambda **kw: (
                calls.append(("whole", int(kw["input_ids"].shape[0])))
                or torch.zeros((int(kw["input_ids"].shape[0]), 2))
            ),
            program=lambda **kw: (
                calls.append(("seg", int(kw["input_ids"].shape[0])))
                or torch.zeros((int(kw["input_ids"].shape[0]), 2))
            ),
            check_left=0,
            wholecheck_left=0,
            segx_left=0,
            h0check_left=0,
            seq=0,
            mk_calls=10,
            whole_calls=0,
            warm=False,
            sync=False,
            stats={},
            _whole_checked=True,
            calls_total=0,
        )
        drv._whole_contexts = lambda r: contextlib.nullcontext()
        drv._serve_contexts = lambda r: contextlib.nullcontext()
        return drv, calls

    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=32),
            model_config=SimpleNamespace(max_model_len=262144),
        ),
        _attn_metadata_builder_ctx=SimpleNamespace(num_reqs=24),
        mamba_slot_read_offsets=torch.zeros(4),
        _cached_comb_key=(24, 24, 24),
        query_start_loc_np=np.arange(0, 132, 4, dtype=np.int32),
        input_batch=SimpleNamespace(
            num_computed_tokens_cpu=np.full(64, 32768, dtype=np.int32)
        ),
        warmup_done=True,
    )

    # wholerows=128 serves b64, b96, and b128 on whole_program:
    drv128, calls128 = _make_driver(128)
    for n_req, rows in ((16, 64), (24, 96), (32, 128)):
        runner._attn_metadata_builder_ctx.num_reqs = n_req
        runner._cached_comb_key = (n_req, n_req, n_req)
        ids = torch.zeros(rows, dtype=torch.int32)
        hit, _ = drv128.try_forward(runner, ids, ids, None, None, model_kwargs={})
        assert hit is True
        assert runner._mk_whole_step is True
    assert calls128 == [("whole", 64), ("whole", 96), ("whole", 128)]
    assert drv128.stats["whole_b96"] == 1
    assert drv128.stats["whole_b128"] == 1

    # Context exceeding whole_cap at b128 still routes cleanly to stock:
    runner.input_batch.num_computed_tokens_cpu = np.full(64, 262144, dtype=np.int32)
    ids128 = torch.zeros(128, dtype=torch.int32)
    hit_over, _ = drv128.try_forward(
        runner, ids128, ids128, None, None, model_kwargs={}
    )
    assert hit_over is False
    assert drv128.stats["stock_whole_ctx"] == 1

    # wholerows=64 remains untouched (routes b96 and b128 to stock):
    runner.input_batch.num_computed_tokens_cpu = np.full(64, 32768, dtype=np.int32)
    drv64, calls64 = _make_driver(64)
    for n_req, rows in ((24, 96), (32, 128)):
        runner._attn_metadata_builder_ctx.num_reqs = n_req
        runner._cached_comb_key = (n_req, n_req, n_req)
        ids = torch.zeros(rows, dtype=torch.int32)
        hit, _ = drv64.try_forward(runner, ids, ids, None, None, model_kwargs={})
        assert hit is False
    assert calls64 == []
    assert drv64.stats["stock_above_whole_b96"] == 1
    assert drv64.stats["stock_above_whole_b128"] == 1
