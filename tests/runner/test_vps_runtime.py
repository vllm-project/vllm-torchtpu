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
"""CPU unit tests for VPS runtime wiring, agreement, host helpers, and warmup bounds."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash
from vllm_torchtpu.runner import (
    l4_agree,
    l4_samp2,
    l4_vpshost,
    tpu_runner,
    vfy_one,
    vps_wiring,
)
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID


class _FakeProcessor(torch.nn.Module):
    def __init__(
        self,
        *,
        org_vocab_size: int = 248320,
        vocab_size: int | None = None,
        scale: float = 1.0,
        soft_cap: float | None = None,
    ):
        super().__init__()
        self.logits_as_input = False
        self.soft_cap = soft_cap
        self.scale = scale
        self.org_vocab_size = org_vocab_size
        self.vocab_size = org_vocab_size if vocab_size is None else vocab_size
        self.last_bias = None

    def get_top_tokens(self, *_a, **_k):
        return None

    def _get_logits(self, h, _head, embedding_bias=None, **_k):
        self.last_bias = embedding_bias
        return h


class _FakeHead(torch.nn.Module):
    def __init__(
        self,
        *,
        tp_size: int = 8,
        start: int = 0,
        end: int = 31040,
        padding: int = 0,
        added: int = 0,
        org_vocab_size: int = 248320,
        vocab_size: int | None = None,
        scale: float = 1.0,
        soft_cap: float | None = None,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.lm_head = SimpleNamespace(
            tp_size=tp_size,
            bias=bias,
            shard_indices=SimpleNamespace(
                org_vocab_start_index=start,
                org_vocab_end_index=end,
                num_org_vocab_padding=padding,
                num_added_elements=added,
            ),
        )
        self.logits_processor = _FakeProcessor(
            org_vocab_size=org_vocab_size,
            vocab_size=vocab_size,
            scale=scale,
            soft_cap=soft_cap,
        )


class TestVpsWiring:
    def test_fallback_slots_and_variants(self):
        assert vps_wiring.fallback_slots(0, 8) == 0
        assert vps_wiring.fallback_slots(3, 8) == 4
        assert vps_wiring.fallback_slots(5, 8) == 8
        assert vps_wiring.fallback_slots(9, 8) is None
        assert vps_wiring.fallback_slots(6, 6) == 6
        assert vps_wiring.fallback_variants(8) == [0, 4, 8]
        assert vps_wiring.fallback_variants(0) == [0]

    def test_range_rows(self):
        top_k = torch.tensor([20, 0, 1000, 64, 10], dtype=torch.int32)
        temps = torch.tensor([0.7, 0.7, 0.7, 0.0, 0.8], dtype=torch.float32)
        # idx 0: in range (20 <= 32)
        # idx 1: out of range (0)
        # idx 2: >= vocab -> 0 -> out of range
        # idx 3: greedy (temp == 0) -> excluded
        # idx 4: in range
        assert vps_wiring.range_rows(top_k, temps, 1000, 32, rows_per_req=4) == 8

    def test_resolve_vps_head_checks(self):
        ok_model = _FakeHead()
        vh, why = vps_wiring.resolve_vps_head(ok_model, block=160, kc=32)
        assert vh is not None and why == ""
        assert vh.shard_width == 31040 and vh.tp_size == 8

        assert (
            vps_wiring.resolve_vps_head(ok_model, 160, 32, dp_lockstep=True)[0] is None
        )
        assert vps_wiring.resolve_vps_head(_FakeHead(tp_size=1), 160, 32)[0] is None
        assert vps_wiring.resolve_vps_head(_FakeHead(padding=16), 160, 32)[0] is None
        assert vps_wiring.resolve_vps_head(_FakeHead(scale=0.5), 160, 32)[0] is None
        assert vps_wiring.resolve_vps_head(_FakeHead(end=160 * 32), 160, 32)[0] is None
        # Padded trailing shard: rank 0 sees padding=0, org_vocab_size != tp*width.
        assert (
            vps_wiring.resolve_vps_head(
                _FakeHead(org_vocab_size=248300), 160, 32
            )[0]
            is None
        )
        # Added tokens on shard rejected.
        assert vps_wiring.resolve_vps_head(_FakeHead(added=4), 160, 32)[0] is None

        # Custom non-passthrough compute_logits rejected.
        class _CustomLogits(_FakeHead):
            def compute_logits(self, hidden_states):
                return hidden_states + 1

        assert vps_wiring.resolve_vps_head(_CustomLogits(), 160, 32)[0] is None

        # local_logits forwards lm_head.bias.
        bias = torch.ones(4)
        biased = _FakeHead(bias=bias)
        vh_b, _ = vps_wiring.resolve_vps_head(biased, 160, 32)
        assert vh_b is not None
        vps_wiring.local_logits(vh_b, torch.zeros((2, 4)))
        assert biased.logits_processor.last_bias is bias

    def test_step_eligible(self):
        batch = SimpleNamespace(
            all_greedy=False, max_num_logprobs=None, req_ids=["r1", "r2"]
        )
        reqs = {
            "r1": SimpleNamespace(
                sampling_params=SimpleNamespace(structured_outputs=None)
            ),
            "r2": SimpleNamespace(
                sampling_params=SimpleNamespace(structured_outputs=None)
            ),
        }
        assert vps_wiring.step_eligible(batch, reqs) is True
        reqs["r2"].sampling_params.structured_outputs = object()
        assert vps_wiring.step_eligible(batch, reqs) is False
        reqs["r2"].sampling_params.structured_outputs = None
        batch.all_greedy = True
        assert vps_wiring.step_eligible(batch, reqs) is False

    def test_verify_fuse_is_strict_and_default_off(self, monkeypatch):
        monkeypatch.delenv("VLLM_TPU_HXS_VERIFY_FUSE", raising=False)
        assert vps_wiring.verify_fuse() is False
        monkeypatch.setenv("VLLM_TPU_HXS_VERIFY_FUSE", "0")
        assert vps_wiring.verify_fuse() is False
        monkeypatch.setenv("VLLM_TPU_HXS_VERIFY_FUSE", "1")
        assert vps_wiring.verify_fuse() is True
        monkeypatch.setenv("VLLM_TPU_HXS_VERIFY_FUSE", "true")
        with pytest.raises(ValueError, match="VLLM_TPU_HXS_VERIFY_FUSE"):
            vps_wiring.verify_fuse()


class TestAgreementAndControllers:
    def test_agreement_clock_and_mismatch_failstop(self):
        runner = SimpleNamespace(warmup_done=False)
        vfy = vfy_one.VfyOne(mode=1, period=4)
        vrng = l4_samp2.VrngCtl(seed=7, device=torch.device("cpu"), period=4)
        agree = l4_agree.register(runner, vfy)
        l4_agree.register(runner, vrng)

        # Warmup steps never tick.
        assert agree.tick(runner) is False
        assert agree.step == 0

        runner.warmup_done = True
        agree.transport = lambda vec: [vec, list(vec)]
        assert agree.tick(runner) is True  # step 1 boundary
        assert vfy.engaged is True
        assert vrng.agreed is True
        assert agree.tick(runner) is False  # step 2
        assert agree.tick(runner) is False  # step 3
        assert agree.tick(runner) is True  # step 4 boundary

        # Header mismatch across ranks must fail-stop.
        def bad_header(vec):
            other = list(vec)
            other[2] += 1
            return [vec, other]

        agree.transport = bad_header
        agree.step = 7  # next tick is step 8 boundary
        with pytest.raises(RuntimeError, match="headers differ"):
            agree.tick(runner)

    def test_vrng_ctl_counter_seed_gating_and_agreement_mismatch(self):
        runner = SimpleNamespace(
            warmup_done=True, input_batch=SimpleNamespace(generators={1: object()})
        )
        ctl = l4_samp2.VrngCtl(seed=5, device=torch.device("cpu"), period=10)
        k = ctl.key(torch.zeros((4, 32)), 2, 4, (4,), True, 0)
        ctl.warm_key(k)
        ctl.apply([ctl.local_vector(), ctl.local_vector()])
        assert ctl.agreed is True

        # Warm unseeded chunk engages.
        assert ctl.begin(runner, k, 0, 1) is True
        # Seeded chunk [0, 2) falls back.
        assert ctl.begin(runner, k, 0, 2) is False
        assert ctl.stats["seeded"] == 1
        # Cold key falls back.
        assert ctl.begin(runner, ("cold",), 0, 1) is False
        assert ctl.stats["cold"] == 1

        # Counter tracks advances without reading device.
        w0 = ctl.counter_word()
        ctl.advanced(ctl.device_counter() + 1)
        assert ctl.counter_word() == w0 + 1

        # Unequal counters across ranks permanently disable VRNG.
        v0 = ctl.local_vector()
        v1 = list(v0)
        v1[3] += 1
        ctl.apply([v0, v1])
        assert ctl.failed is True
        assert ctl.agreed is False

    def test_sampsnap_and_async_counts(self):
        calls = 0

        class _Batch:
            def __init__(self):
                self.req_ids = ["a", "b"]

            def add_request(self, rid: str):
                self.req_ids.append(rid)

        class _Runner:
            def __init__(self):
                self.input_batch = _Batch()
                self._vps_fb_max = 8

            def _padded_sampling_params(self, s, e, padded, dtype, device):
                nonlocal calls
                calls += 1
                return (
                    torch.ones((padded, 1), dtype=dtype, device=device),
                    torch.zeros((padded, 1), dtype=torch.int32, device=device),
                    torch.ones((padded, 1), dtype=torch.float32, device=device),
                )

            def _upload_unless_unchanged(self, slot, tensor):
                return tensor

        r = _Runner()
        snap = l4_vpshost.SampSnap()
        p1 = snap.params(r, 0, 2, 4, torch.float32, torch.device("cpu"))
        p2 = snap.params(r, 0, 2, 4, torch.float32, torch.device("cpu"))
        assert p1 is p2 and calls == 1

        snap.put_rows(r, 0, 2, 4)
        assert snap.get_rows(r, 0, 2) == 4
        # Adding a request invalidates the snapshot.
        r.input_batch.add_request("c")
        assert snap.get_rows(r, 0, 2) is l4_vpshost.MISS
        snap.params(r, 0, 2, 4, torch.float32, torch.device("cpu"))
        assert calls == 2

        # AsyncCounts drains in issue order once events report ready.
        done = [False, True]

        class _Ev:
            def __init__(self, idx):
                self.idx = idx

            def query(self):
                return done[self.idx]

            def synchronize(self):
                done[self.idx] = True

        ev_i = iter([_Ev(0), _Ev(1)])
        ac = l4_vpshost.AsyncCounts(event_fn=lambda: next(ev_i))
        ac.issue(10, torch.tensor([1, 1, 0]))
        ac.issue(20, torch.tensor([2, 2, 0]))
        assert ac.ready() == []  # head still pending
        done[0] = True
        assert ac.ready() == [(10, [1, 1, 0]), (20, [2, 2, 0])]

    def test_vfy_one_key_versions_same_args_and_warm_alias(self):
        a = torch.zeros(4, dtype=torch.int32)
        b = torch.zeros(4, dtype=torch.int32)
        assert vfy_one.key([a, b]) != vfy_one.key([a, a])
        assert vfy_one.same_args((a, 1), (a, 1)) is True
        assert vfy_one.same_args((a, 1), (b, 1)) is False
        v0 = vfy_one.versions((a, 1))
        a.add_(1)
        assert vfy_one.versions((a, 1)) != v0

        dl = torch.zeros(4, dtype=torch.int32)
        spec = vfy_one.VfySeedSpec(
            fn=lambda x, y: (x, y),
            args=(torch.zeros(4, dtype=torch.int32), 2),
            base_args=(torch.zeros(4, dtype=torch.int32), 2),
        )
        aliased_spec, ok = tpu_runner._vfy_warm_alias(spec, dl)
        assert ok is True
        assert aliased_spec.args[0] is dl

    def test_vfy_one_env_parsing(self, monkeypatch):
        monkeypatch.delenv("VLLM_TPU_VPS_VFY_ONE", raising=False)
        assert envs.vfy_one_value() == 0
        assert vfy_one.from_env(envs) is None
        monkeypatch.setenv("VLLM_TPU_VPS_VFY_ONE", "2")
        assert envs.vfy_one_value() == 2
        assert envs.VLLM_TPU_VPS_VFY_ONE is True
        v = vfy_one.from_env(envs)
        assert v is not None and v.mode == 2
        monkeypatch.setenv("VLLM_TPU_VPS_VFY_ONE", "3")
        with pytest.raises(ValueError, match="VLLM_TPU_VPS_VFY_ONE"):
            envs.vfy_one_value()


class TestRunnerHelpersAndCompileHash:
    def test_read_offset_scatter_operands_matches_update(self):
        next_tokens = torch.tensor(
            [
                [10, 20, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
                [5, 6, 7, 8],
                [1, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            ],
            dtype=torch.int32,
        )
        g0 = torch.tensor([3, 5, 7, 0], dtype=torch.int32)
        g1 = torch.tensor([13, 15, 17, 0], dtype=torch.int32)
        idx, vals = tpu_runner._read_offset_scatter_operands(
            next_tokens, torch.tensor(2, dtype=torch.int64), [g0, g1], torch.int32
        )
        buf = torch.zeros(20, dtype=torch.int32)
        buf.index_put_((idx,), vals)
        assert int(buf[3]) == 1 and int(buf[13]) == 1
        assert int(buf[5]) == 3 and int(buf[15]) == 3
        # Row 2 >= num_reqs(2) -> 0
        assert int(buf[7]) == 0 and int(buf[17]) == 0

    def test_pad_rejected(self, monkeypatch):
        runner = SimpleNamespace(max_num_reqs=8)
        t = torch.tensor([1, 2, 0], dtype=torch.int32)
        monkeypatch.delenv("VLLM_TPU_SPEC_TAIL_REJ_PAD", raising=False)
        out_off = tpu_runner.TPUModelRunner._pad_rejected(runner, t)
        assert torch.equal(out_off, t)
        monkeypatch.setenv("VLLM_TPU_SPEC_TAIL_REJ_PAD", "1")
        out_on = tpu_runner.TPUModelRunner._pad_rejected(runner, t)
        assert out_on.tolist() == [1, 2, 0, 0, 0, 0, 0, 0]

    def test_spec_verify_full_draft_pairs(self, monkeypatch):
        runner = SimpleNamespace(
            max_num_reqs=64,
            num_tokens_paddings=[16, 32, 64, 128, 256],
            num_reqs_paddings=[8, 16, 32, 64],
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            _spec_verify_bucket_reachable=lambda nt, nr: True,
        )
        monkeypatch.setenv("VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS", "64")
        pairs = tpu_runner.TPUModelRunner._spec_verify_full_draft_pairs(
            runner,
            max_reqs=32,
            req_bucket=32,
            max_logits_len=128,
            served_only=True,
            vps_on=True,
        )
        assert pairs == [(256, 64)]

    def test_compile_hash_respects_hashed_vs_host_only_vps_envs(self, monkeypatch):
        cfg = SimpleNamespace(
            cache_config=SimpleNamespace(
                resolved_gpu_memory_utilization=0.9,
                num_gpu_blocks=1024,
                num_gpu_blocks_override=None,
                mamba_cache_mode="none",
                mamba_block_size=3072,
                prefix_match_unit=None,
            ),
            model_config=SimpleNamespace(
                max_model_len=4096, architecture="Qwen3_5MoeForCausalLM"
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=2048, max_num_seqs=16
            ),
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            speculative_config=None,
        )
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            base = compute_tpu_compilation_hash(cfg)
            # Host-only knobs must NOT change the compile hash.
            monkeypatch.setenv("VLLM_TPU_VPS_WARM_DRAWS", "4")
            monkeypatch.setenv("VLLM_TPU_L4_SAMP_SNAP", "1")
            monkeypatch.setenv("VLLM_TPU_L4_SAMP_FB_ORDER", "1")
            monkeypatch.setenv("VLLM_TPU_L4_VPS_STATS_ASYNC", "1")
            monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "64")
            monkeypatch.setenv("VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", "1")
            monkeypatch.setenv("VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY", "1")
            assert compute_tpu_compilation_hash(cfg) == base

            # Compile-affecting knobs MUST change the compile hash.
            monkeypatch.setenv("VLLM_TPU_VPS_VERIFY", "1")
            assert compute_tpu_compilation_hash(cfg) != base
            with_vps = compute_tpu_compilation_hash(cfg)
            monkeypatch.setenv("VLLM_TPU_HXS_VERIFY_FUSE", "1")
            assert compute_tpu_compilation_hash(cfg) != with_vps
