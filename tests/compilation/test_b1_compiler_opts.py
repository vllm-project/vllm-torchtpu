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
"""CPU unit tests for compiler and peer-replay optimizations."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.compilation.piecewise_backend import PiecewiseBackend
from vllm.config.utils import Range

import vllm_torchtpu
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner.utils import peer_replay_scheduler


class TestCodeLayoutAndCacheKeys:
    def test_code_layout_overrides_respects_max_tokens(self, monkeypatch):
        monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", "0")
        assert tpu_compiler.code_layout_overrides(32) == {}
        assert tpu_compiler.code_layout_overrides(None) == {}

        monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", "64")
        assert tpu_compiler.code_layout_overrides(1) == {
            "xla_tpu_enable_deduplicated_calls": "DISABLED"
        }
        assert tpu_compiler.code_layout_overrides(64) == {
            "xla_tpu_enable_deduplicated_calls": "DISABLED"
        }
        assert tpu_compiler.code_layout_overrides(65) == {}
        assert tpu_compiler.code_layout_overrides(None) == {}

    def test_compile_env_classification(self):
        # Compile-affecting knob must NOT be ignored so cache keys distinguish it.
        assert (
            "TPU_NO_CODE_FUNCTIONS_MAX_TOKENS"
            not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        )
        # Host-only knobs MUST be ignored so toggling them keeps the compile cache.
        for key in (
            "VLLM_TPU_ADMIT_OFF",
            "VLLM_TPU_DEFER_FIN",
            "VLLM_TPU_FANIN_LATE",
            "VLLM_TPU_PREPROC_IN_WAIT",
            "VLLM_TPU_NEWREQ_BLKARR",
            "VLLM_TPU_PAM_INCR",
            "VLLM_TPU_GC_WORKER",
            "VLLM_TPU_GC_WORKER_LOG",
            "VLLM_TPU_HD_REQVEC",
            "VLLM_TPU_HD_STAGE_CPU",
            "VLLM_TPU_L6_SEED_SPEC",
            "VLLM_TPU_PEER_REPLAY_CLAIMS",
            "VLLM_TPU_PEER_REPLAY_GROUPS",
        ):
            assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    def test_model_cache_key_dirnames_includes_sample(self, tmp_path: Path):
        assert "sample" in tpu_compiler._MODEL_CACHE_KEY_DIRNAMES
        sample_dir = tmp_path / "vllm_torchtpu" / "models" / "demo" / "sample"
        sample_dir.mkdir(parents=True)
        (sample_dir / "candidate.py").write_text("x = 1\n")
        relpaths = tpu_compiler._model_cache_key_relpaths(tmp_path)
        assert "vllm_torchtpu/models/demo/sample" in relpaths


class TestPeerReplayClaimsAndGroups:
    def test_peer_replay_claims_env_selects_claims_scheduler(self, monkeypatch):
        cfg = SimpleNamespace(additional_config={})
        monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
        monkeypatch.setenv("VLLM_TPU_PEER_REPLAY_CLAIMS", "0")
        assert peer_replay_scheduler(cfg) == "static"

        monkeypatch.setenv("VLLM_TPU_PEER_REPLAY_CLAIMS", "1")
        assert peer_replay_scheduler(cfg) == "claims"

        # Explicit additional_config takes precedence over env toggle.
        cfg_static = SimpleNamespace(
            additional_config={"peer_replay_scheduler": "static"}
        )
        assert peer_replay_scheduler(cfg_static) == "static"

    def test_replay_peer_group_filters_by_host_and_fingerprint(self, monkeypatch):
        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        fp = tpu_compiler._graph_fingerprint(gm)
        assert fp is not None
        host = os.uname().nodename

        fake_gathered = [
            (0, 0, host, fp, "rank_0_0"),
            (1, 1, host, "other-fp", "rank_1_0"),
            (2, 2, host, fp, "rank_2_0"),
            (4, 0, "other-host", fp, "rank_4_0"),
        ]

        import torch.distributed as dist

        monkeypatch.setenv("LOCAL_RANK", "2")
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: 2)
        monkeypatch.setattr(dist, "get_world_size", lambda g=None: len(fake_gathered))

        def _fake_gather(out, obj, group=None):
            out[:] = fake_gathered

        monkeypatch.setattr(dist, "all_gather_object", _fake_gather)
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_world_group",
            lambda: SimpleNamespace(cpu_group="cpu-grp"),
        )

        peers = tpu_compiler.replay_peer_group(gm, rank_dir="rank_2_0")
        assert peers == [(0, 0, "rank_0_0"), (2, 2, "rank_2_0")]

    def test_replay_peer_group_joins_gather_when_fingerprint_is_none(self, monkeypatch):
        """A rank whose fingerprint fails must still join all_gather_object."""
        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        host = os.uname().nodename

        import torch.distributed as dist

        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", lambda _g: None)
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: 1)
        monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)

        gathered_objs = []

        def _fake_gather(out, obj, group=None):
            gathered_objs.append(obj)
            out[:] = [(0, 0, host, "fp-0", "rank_0_0"), obj]

        monkeypatch.setattr(dist, "all_gather_object", _fake_gather)
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_world_group",
            lambda: SimpleNamespace(cpu_group="cpu-grp"),
        )

        assert tpu_compiler.replay_peer_group(gm, rank_dir="rank_1_0") is None
        assert len(gathered_objs) == 1
        assert gathered_objs[0][3] is None

    def test_compile_all_ranges_uses_peer_replay_group_and_allowed_dirs(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
        monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "1")
        monkeypatch.setenv("VLLM_TPU_PEER_REPLAY_CLAIMS", "0")
        monkeypatch.setenv("VLLM_TPU_PEER_REPLAY_GROUPS", "1")
        monkeypatch.setenv("LOCAL_RANK", "2")

        orig_compile_all = PiecewiseBackend.compile_all_ranges
        try:
            monkeypatch.setattr(
                "vllm.compilation.piecewise_backend.create_concrete_args",
                lambda g, s: [torch.zeros(s)],
            )
            vllm_torchtpu._patch_vllm_compile_all_ranges()
            monkeypatch.setattr(
                "vllm.distributed.parallel_state.get_world_group",
                lambda: SimpleNamespace(world_size=4),
            )
            monkeypatch.setattr(
                "vllm.distributed.parallel_state.get_node_count", lambda: 1
            )
            # Only slots 0 and 2 share our graph fingerprint (2 owners total).
            monkeypatch.setattr(
                tpu_compiler,
                "replay_peer_group",
                lambda g, rank_dir=None: [(0, 0, "rank_0_0"), (2, 2, "rank_2_0")],
            )

            observed: list[tuple[int, float, set[str] | None]] = []

            class _FakeCompilerManager:
                disable_cache = False
                compiler = SimpleNamespace(cache_dir="/tmp/c/rank_2_0/p")

                def compile(self, *args, compile_range, **kwargs):
                    observed.append(
                        (
                            compile_range.start,
                            getattr(tpu_compiler._peer_wait, "timeout_s", 0.0),
                            getattr(tpu_compiler._peer_wait, "allowed_dirs", None),
                        )
                    )
                    return lambda *a: a

            gm = torch.fx.symbolic_trace(lambda x: x + 1)
            entries = {
                Range(s, s): SimpleNamespace(
                    compile_range=Range(s, s), compiled=False, runnable=None
                )
                for s in (16, 32, 64, 128)
            }
            backend = SimpleNamespace(
                graph=gm,
                range_entries=entries,
                vllm_config=SimpleNamespace(additional_config={}),
                vllm_backend=SimpleNamespace(
                    compiler_manager=_FakeCompilerManager(),
                    inductor_config={},
                    is_encoder=False,
                ),
                compilation_config=SimpleNamespace(),
                piecewise_compile_index=0,
                total_piecewise_compiles=1,
                _log_compile_start=lambda r: None,
            )
            PiecewiseBackend.compile_all_ranges(backend)

            # Snake deal over 2 owners [slot 0, slot 2] for [128, 64, 32, 16]:
            # turn 0: 128 -> slot 0, 64 -> slot 2 (ours)
            # turn 1 (reversed): 32 -> slot 2 (ours), 16 -> slot 0
            # Ours compiled first with wait=0, allowed=None; others replayed with
            # wait>0 and allowed={"rank_0_0", "rank_2_0"}.
            own_sizes = [s for s, w, _ in observed if w == 0.0]
            peer_rows = [(s, dirs) for s, w, dirs in observed if w > 0.0]
            assert own_sizes == [64, 32]
            assert [s for s, _ in peer_rows] == [128, 16]
            assert all(dirs == {"rank_0_0", "rank_2_0"} for _, dirs in peer_rows)
        finally:
            PiecewiseBackend.compile_all_ranges = orig_compile_all
