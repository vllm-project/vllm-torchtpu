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
"""CPU unit tests for high-concurrency runner optimizations."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import torch

from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
    SequenceLayoutPlan,
)
from vllm_torchtpu.runner import gc_worker, hostdiet
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID


class TestGcWorker:
    def test_untrack_int_list_and_lockstep_policy(self, monkeypatch):
        saved_thresh = gc.get_threshold()
        gc_worker._reset_for_tests()
        try:
            ints = [1, 2, 3, 4]
            mixed = [1, "x"]
            assert gc_worker.untrack_int_list(ints) is True
            assert gc.is_tracked(ints) is False
            assert gc_worker.untrack_int_list(mixed) is False
            assert gc.is_tracked(mixed) is True

            # LOG-only mode installs counters without changing threshold.
            monkeypatch.setenv("VLLM_TPU_GC_WORKER", "0")
            monkeypatch.setenv("VLLM_TPU_GC_WORKER_LOG", "1")
            line = gc_worker.start(SimpleNamespace(rank=2, local_rank=2))
            assert line is not None and "policy=0" in line
            assert gc.get_threshold() == saved_thresh
            gc_worker._reset_for_tests()

            # Policy mode freezes, raises gen-2 threshold, untracks token lists,
            # and runs scheduled gen-2 GC every N steps.
            monkeypatch.setenv("VLLM_TPU_GC_WORKER", "3")
            line2 = gc_worker.start(SimpleNamespace(rank=0, local_rank=0))
            assert line2 is not None and "policy=1" in line2
            assert gc.get_threshold()[2] == gc_worker.DEFAULT_GEN2_THRESHOLD

            p_list = [10, 20, 30]
            o_list = [40, 50]
            reqs = {
                "r1": SimpleNamespace(prompt_token_ids=p_list, output_token_ids=o_list)
            }
            sched_out = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
                scheduled_cached_reqs=SimpleNamespace(),
            )
            gc_worker.untrack_new(reqs, sched_out)
            assert gc.is_tracked(p_list) is False
            assert gc.is_tracked(o_list) is False
            assert gc_worker._W.untracked == 2

            gc_worker.step_wait()
            gc_worker.step_wait()
            assert gc_worker._W.scheduled == 0
            gc_worker.step_wait()
            assert gc_worker._W.scheduled == 1
        finally:
            gc_worker._reset_for_tests()
            gc.set_threshold(*saved_thresh)


class TestHostdiet:
    def test_stage_cpu_skips_tpu_events(self, monkeypatch):
        hostdiet._reset_for_tests()
        monkeypatch.setenv("VLLM_TPU_HD_STAGE_CPU", "1")
        monkeypatch.setattr(
            "vllm_torchtpu.runner.stage_timing.TpuEvent",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("TpuEvent called")),
        )
        st = RunnerStageTiming(rank=0)
        with st.stage("forward"):
            pass
        cpu, dev = st.take_samples()
        assert len(cpu) == 1 and cpu[0][1] == "forward"
        assert dev == []
        assert hostdiet._S.counts.get("stage_cpu") == 1
        hostdiet._reset_for_tests()

    def test_reqvec_substitution_and_rejected_index_parity(self, monkeypatch):
        hostdiet._reset_for_tests()
        num_reqs = 56
        req_ids = [f"r{i}" for i in range(num_reqs)]
        copy_map = {f"r{i}": i * 2 for i in range(0, num_reqs, 2)}
        n_sched = np.array([(i % 4) + 1 for i in range(num_reqs)], dtype=np.int32)
        total_toks = int(n_sched.sum())

        plan = SequenceLayoutPlan(
            descriptor=SequenceLayoutDescriptor(kind=SequenceLayoutKind.ALL),
            global_num_tokens=total_toks,
            global_padded_num_tokens=total_toks + 8,
            local_num_tokens=total_toks,
            local_padded_num_tokens=total_toks + 8,
            token_slice=slice(0, total_toks),
            logits_indices_cpu=torch.zeros(num_reqs, dtype=torch.int32),
            _request_major_to_packed_token_indices=None,
        )
        runner = object.__new__(TPUModelRunner)
        runner.input_batch = SimpleNamespace(req_ids=req_ids)
        runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
        runner.pcp_manager = None
        runner._last_sequence_layout_plan = plan
        runner._pre_async_results = SimpleNamespace(
            req_id_to_index_copy=copy_map,
            spec_decode_num_rejected_tokens=torch.zeros(1),
        )

        # Compare stock vs REQVEC for _prepare_async_token_substitution_indices.
        monkeypatch.setenv("VLLM_TPU_HD_REQVEC", "0")
        stock_cur, stock_src = runner._prepare_async_token_substitution_indices(
            0, num_reqs, n_sched
        )
        monkeypatch.setenv("VLLM_TPU_HD_REQVEC", "1")
        fast_cur, fast_src = runner._prepare_async_token_substitution_indices(
            0, num_reqs, n_sched
        )
        assert np.array_equal(fast_cur, stock_cur)
        assert np.array_equal(fast_src, stock_src)
        assert hostdiet._S.counts.get("reqvec_subst") == 1

        # Compare stock vs REQVEC for _hd_rejected_index.
        stock_seq = np.full(64, -1, dtype=np.int32)
        stock_pos = np.full(total_toks + 8, -1, dtype=np.int32)
        acc = 0
        for i in range(num_reqs):
            pos = copy_map.get(req_ids[i])
            if pos is not None:
                stock_seq[i] = pos
                stock_pos[acc : acc + int(n_sched[i])] = pos
            acc += int(n_sched[i])

        fast_seq = np.full(64, -1, dtype=np.int32)
        fast_pos = np.full(total_toks + 8, -1, dtype=np.int32)
        assert runner._hd_rejected_index(fast_seq, fast_pos, 0, num_reqs, n_sched)
        assert np.array_equal(fast_seq, stock_seq)
        assert np.array_equal(fast_pos, stock_pos)
        hostdiet._reset_for_tests()

    def test_reqvec_modify_prev_results_parity(self, monkeypatch):
        hostdiet._reset_for_tests()
        num_reqs = 52
        max_len = 32
        max_gen = 4

        def _run(reqvec_val: str):
            monkeypatch.setenv("VLLM_TPU_HD_REQVEC", reqvec_val)
            sampled = torch.full(
                (num_reqs, max_gen), INVALID_TOKEN_ID, dtype=torch.int32
            )
            req_states = []
            req_id_to_idx = {}
            num_tokens_no_spec = np.zeros(num_reqs, dtype=np.int32)
            token_ids_cpu = np.zeros((num_reqs, max_len), dtype=np.int32)
            num_draft = {}
            for i in range(num_reqs):
                n_keep = (i % max_gen) + 1
                sampled[i, :n_keep] = torch.arange(100 + i * 10, 100 + i * 10 + n_keep)
                st = SimpleNamespace(output_token_ids=[1, 2, -1, -1, -1, -1])
                req_states.append((i, st, 10, f"r{i}"))
                req_id_to_idx[f"r{i}"] = i
                num_tokens_no_spec[i] = 10
                num_draft[i] = max_gen - 1

            runner = object.__new__(TPUModelRunner)
            runner.input_batch = SimpleNamespace(
                req_id_to_index=req_id_to_idx,
                num_tokens_no_spec=num_tokens_no_spec,
                token_ids_cpu=token_ids_cpu,
            )
            runner._pre_async_results = SimpleNamespace(
                req_ids=[f"r{i}" for i in range(num_reqs)],
                request_seq_lens=req_states,
                discard_sampled_tokens_req_indices=[3],
                num_draft_per_req=num_draft,
                wait_for_copy=lambda: sampled,
            )
            runner._modify_prev_results()
            return (
                [s.output_token_ids for _, s, _, _ in req_states],
                num_tokens_no_spec,
                token_ids_cpu,
            )

        out_stock = _run("0")
        out_fast = _run("1")
        assert out_fast[0] == out_stock[0]
        assert np.array_equal(out_fast[1], out_stock[1])
        assert np.array_equal(out_fast[2], out_stock[2])
        assert hostdiet._S.counts.get("reqvec_commit") == 1
        hostdiet._reset_for_tests()
