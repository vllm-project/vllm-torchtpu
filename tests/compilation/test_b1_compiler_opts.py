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

import contextlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.compilation.piecewise_backend import PiecewiseBackend
from vllm.config.utils import Range

import vllm_torchtpu
from vllm_torchtpu.compilation import shape_variants, tpu_compiler
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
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

    def test_compile_enters_code_layout_options_for_small_static_range(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", "64")
        entered: list[dict[str, str]] = []

        @contextlib.contextmanager
        def _fake_custom_compiler_options(overrides: dict[str, str]):
            entered.append(dict(overrides))
            yield

        fake_compiler_options = types.ModuleType("torch_tpu._internal.compiler_options")
        fake_compiler_options.__dict__["custom_compiler_options"] = (
            _fake_custom_compiler_options
        )
        monkeypatch.setitem(
            sys.modules, "torch_tpu._internal.compiler_options", fake_compiler_options
        )
        monkeypatch.setattr(
            tpu_compiler, "_tpu_backend", lambda g, inputs: lambda *a: a
        )

        adaptor = tpu_compiler.TpuCompilerAdaptor()
        gm = torch.fx.symbolic_trace(lambda x: x + 1)

        adaptor.compile(gm, [torch.zeros(16)], {}, Range(16, 16))
        assert entered == [{"xla_tpu_enable_deduplicated_calls": "DISABLED"}]

        adaptor.compile(gm, [torch.zeros(128)], {}, Range(128, 128))
        assert len(entered) == 1

        adaptor.compile(gm, [torch.zeros(16)], {}, Range(1, 16))
        assert len(entered) == 1

    def test_compile_env_classification(self):
        # Compile-affecting knob must NOT be ignored so cache keys distinguish it,
        # and must be forwarded to Ray workers via TpuPlatform.additional_env_vars.
        assert (
            "TPU_NO_CODE_FUNCTIONS_MAX_TOKENS"
            not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        )
        assert "TPU_NO_CODE_FUNCTIONS_MAX_TOKENS" in TpuPlatform.additional_env_vars
        # Host-only knobs MUST be ignored so toggling them keeps the compile cache.
        for key in (
            "VLLM_TPU_FAST_COMPILED_CALL",
            "VLLM_TPU_FAST_CALL_GUARD_MEMO",
            "VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE",
            "VLLM_TPU_FAST_CALL_LOG_EVERY",
            "VLLM_TPU_FAST_CALL_HELPERS",
            "VLLM_TPU_PEER_REPLAY_CLAIMS",
        ):
            assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    def test_model_cache_key_dirnames_includes_sample(self, tmp_path: Path):
        assert "sample" in tpu_compiler._MODEL_CACHE_KEY_DIRNAMES
        sample_dir = tmp_path / "vllm_torchtpu" / "models" / "demo" / "sample"
        sample_dir.mkdir(parents=True)
        (sample_dir / "candidate.py").write_text("x = 1\n")
        relpaths = tpu_compiler._model_cache_key_relpaths(tmp_path)
        assert "vllm_torchtpu/models/demo/sample" in relpaths


class TestPeerReplayClaims:
    def test_peer_replay_claims_selects_claims_scheduler(self, monkeypatch):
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

        # Setting VLLM_TPU_PEER_REPLAY_CLAIMS=1 with precompile flags off raises.
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
        with pytest.raises(ValueError, match="VLLM_TPU_PEER_REPLAY_CLAIMS=1"):
            peer_replay_scheduler(cfg)

    def test_peer_replay_claims_asymmetric_warm_cold_and_distinct_fingerprints(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """VLLM_TPU_PEER_REPLAY_CLAIMS=1 uses non-collective claims so a warm
        rank skipping compile_all_ranges or PP stages with distinct graphs
        never deadlock."""
        monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
        monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
        monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "1")
        monkeypatch.setenv("VLLM_TPU_PEER_REPLAY_CLAIMS", "1")
        monkeypatch.setenv("LOCAL_RANK", "1")

        monkeypatch.setattr(
            shape_variants, "_deferred_compiler", shape_variants._deferred_compiler
        )
        orig_compile_all = PiecewiseBackend.compile_all_ranges
        try:
            monkeypatch.setattr(
                "vllm.compilation.piecewise_backend.create_concrete_args",
                lambda g, s: [torch.zeros(s)],
            )
            vllm_torchtpu._patch_vllm_compile_all_ranges()

            def _run_rank(
                rank_dir: str, gm: torch.fx.GraphModule, sizes: tuple[int, ...]
            ):
                compiled: list[int] = []

                class _FakeCompilerManager:
                    disable_cache = False
                    compiler = SimpleNamespace(
                        cache_dir=str(tmp_path / "hash0" / rank_dir / "backbone")
                    )

                    def compile(self, *args, compile_range, **kwargs):
                        compiled.append(compile_range.start)
                        return lambda *a: a

                entries = {
                    Range(s, s): SimpleNamespace(
                        compile_range=Range(s, s), compiled=False, runnable=None
                    )
                    for s in sizes
                }
                backend = SimpleNamespace(
                    graph=gm,
                    range_entries=entries,
                    vllm_config=SimpleNamespace(
                        additional_config={"_peer_replay_run_id": "run-asym"},
                        compilation_config=SimpleNamespace(
                            cache_dir=str(tmp_path / "hash0" / rank_dir / "backbone")
                        ),
                    ),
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
                return compiled

            # Warm rank 0 hits AOT cache (never calls compile_all_ranges); cold
            # rank 1 claims and compiles all ranges without hanging.
            gm_a = torch.fx.symbolic_trace(lambda x: x + 1)
            assert _run_rank("rank_1_0", gm_a, (16, 32, 64)) == [64, 32, 16]

            # Distinct PP-stage graph fingerprint uses its own isolated claim dir.
            gm_b = torch.fx.symbolic_trace(lambda x: x * 2)
            assert _run_rank("rank_2_0", gm_b, (16, 32)) == [32, 16]
        finally:
            PiecewiseBackend.compile_all_ranges = orig_compile_all
