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
"""Unit tests for EngineCore and APIServer structured-output patches."""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys
import threading
import types
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.structured_decoding import engine_core_patches as ecp
from vllm_torchtpu.structured_decoding import shm_bitmask_ring as shm_mod

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"


class _FakeMatcher:
    """Deterministic stateful mock mirroring xgrammar.GrammarMatcher."""

    def __init__(
        self,
        seed: int,
        stop_token_ids: list[int] | tuple[int, ...] | None = (2,),
        reject_token: int | None = None,
        expose_stop_ids: bool = True,
    ) -> None:
        self.seed = seed
        self.state = seed
        self.reject_token = reject_token
        self.terminated = False
        self.accepted_history: list[int] = []
        self._state_stack: list[tuple[int, bool]] = []
        self.is_terminated_calls = 0
        self.rollback_calls: list[int] = []
        self._stop_ids = list(stop_token_ids) if stop_token_ids is not None else []
        if expose_stop_ids:
            self.stop_token_ids = list(self._stop_ids)

    def accept_token(self, token_id: int) -> bool:
        if self.terminated:
            return False
        if self.reject_token is not None and token_id == self.reject_token:
            return False
        self._state_stack.append((self.state, self.terminated))
        self.accepted_history.append(int(token_id))
        self.state = (self.state * 131 + int(token_id) + 7) & 0x7FFFFFFF
        if int(token_id) in self._stop_ids:
            self.terminated = True
        return True

    def rollback(self, num_tokens: int) -> None:
        self.rollback_calls.append(num_tokens)
        for _ in range(num_tokens):
            self.accepted_history.pop()
            self.state, self.terminated = self._state_stack.pop()

    def is_terminated(self) -> bool:
        self.is_terminated_calls += 1
        return self.terminated

    def fill_next_token_bitmask(self, bitmask: torch.Tensor, idx: int) -> None:
        num_words = bitmask.shape[1]
        base = self.state
        row = [(base + w * 17) & 0x7FFFFFFF for w in range(num_words)]
        bitmask[idx] = torch.tensor(row, dtype=torch.int32)


def _make_fake_xgrammar_module(
    *, set_dunder_version: bool = True
) -> tuple[types.ModuleType, dict[str, list]]:
    stats: dict[str, list] = {
        "max_threads": [],
        "fill_chunks": [],
        "fill_threads": [],
        "from_json_schema": [],
    }
    lock = threading.Lock()

    class _FakeBatchGrammarMatcher:
        def __init__(self, max_threads: int = 1) -> None:
            assert max_threads == 1, f"Expected max_threads=1, got {max_threads}"
            with lock:
                stats["max_threads"].append(max_threads)

        def batch_fill_next_token_bitmask(
            self,
            matchers: list[_FakeMatcher],
            bitmask: torch.Tensor,
            indices: list[int] | None = None,
        ) -> None:
            with lock:
                stats["fill_chunks"].append(len(matchers))
                stats["fill_threads"].append(threading.get_ident())
            for i, matcher in enumerate(matchers):
                row_idx = indices[i] if indices is not None else i
                matcher.fill_next_token_bitmask(bitmask, row_idx)

    class _FakeGrammar:
        @staticmethod
        def from_json_schema(schema: Any) -> str:
            with lock:
                stats["from_json_schema"].append(schema)
            return "compiled_schema"

    xgr_mod = types.ModuleType("xgrammar")
    if set_dunder_version:
        xgr_mod.__version__ = "0.2.8-test"  # type: ignore[attr-defined]
    xgr_mod.BatchGrammarMatcher = _FakeBatchGrammarMatcher  # type: ignore[attr-defined]
    xgr_mod.Grammar = _FakeGrammar  # type: ignore[attr-defined]
    return xgr_mod, stats


@contextlib.contextmanager
def _fake_vllm_env(xgr_mod: types.ModuleType | None):
    """Install isolated fake vLLM v0.34.0 + xgrammar modules for unit tests."""

    class StructuredOutputOptions(Enum):
        JSON = "json"

    @dataclass
    class GrammarOutput:
        structured_output_request_ids: list[str]
        grammar_bitmask: np.ndarray

    @dataclass
    class XgrammarGrammar:
        vocab_size: int
        matcher: Any
        ctx: Any = None
        num_processed_tokens: int = 0
        _is_terminated: bool = False

        def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
            if self._is_terminated:
                return True
            for num_accepted, token in enumerate(tokens):
                if not self.matcher.accept_token(token):
                    if num_accepted:
                        self.matcher.rollback(num_accepted)
                        self.num_processed_tokens -= num_accepted
                        self._is_terminated = self.matcher.is_terminated()
                    return False
                self.num_processed_tokens += 1
                self._is_terminated = self.matcher.is_terminated()
                if self._is_terminated:
                    break
            return True

        def fill_bitmask(self, bitmask: torch.Tensor, idx: int) -> None:
            self.matcher.fill_next_token_bitmask(bitmask, idx)

        def is_terminated(self) -> bool:
            return self._is_terminated

    compiled_schemas: list[tuple[Any, str]] = []
    prewarm_fills: list[int] = []

    class XgrammarBackend:
        def __init__(self, vllm_config, tokenizer, vocab_size: int) -> None:
            self.vllm_config = vllm_config
            self.tokenizer = tokenizer
            self.vocab_size = vocab_size

        def allocate_token_bitmask(self, max_rows: int) -> torch.Tensor:
            num_words = (self.vocab_size + 31) // 32
            return torch.zeros((max_rows, num_words), dtype=torch.int32)

        def compile_grammar(
            self, req_type: Any, grammar_spec: str, stop_token_ids=None
        ) -> XgrammarGrammar:
            compiled_schemas.append((req_type, grammar_spec))
            matcher = _FakeMatcher(seed=101, stop_token_ids=[2])

            class _TrackingGrammar(XgrammarGrammar):
                def fill_bitmask(self, bitmask: torch.Tensor, idx: int) -> None:
                    prewarm_fills.append(int(bitmask.data_ptr()))
                    super().fill_bitmask(bitmask, idx)

            return _TrackingGrammar(vocab_size=self.vocab_size, matcher=matcher)

        def destroy(self) -> None:
            pass

    class StructuredOutputManager:
        def __init__(self, vllm_config) -> None:
            self.vllm_config = vllm_config
            self.backend = None
            self.backend_name = None
            self.reasoner_cls = None
            self.enable_in_reasoning = False
            self._grammar_bitmask = None
            self._full_mask = torch.tensor(-1, dtype=torch.int32)
            self.tokenizer = "fake_tok"
            self.orig_gb_calls = 0

        def _get_constraint_bounds(
            self, request, spec_tokens, spec_tokens_committed=False
        ):
            if getattr(request.structured_output_request, "reasoning_ended", True):
                return SimpleNamespace(grammar_start=0, constraint_start=0)
            return SimpleNamespace(grammar_start=1, constraint_start=1)

        def _masked_reasoning_ends(self, request) -> tuple[int, ...]:
            return getattr(request.structured_output_request, "masked_ends", ())

        def grammar_bitmask(
            self, requests, structured_output_request_ids, scheduled_spec_decode_tokens
        ):
            self.orig_gb_calls += 1
            if not structured_output_request_ids:
                return None
            if self._grammar_bitmask is None:
                assert self.backend is not None
                self._grammar_bitmask = self.backend.allocate_token_bitmask(
                    self.vllm_config.scheduler_config.max_num_seqs
                )
            for idx, req_id in enumerate(structured_output_request_ids):
                req = requests[req_id]
                sreq = req.structured_output_request
                grammar = sreq.grammar
                apply_bm = self._get_constraint_bounds(req, ()).constraint_start == 0
                if apply_bm and not grammar.is_terminated():
                    grammar.fill_bitmask(self._grammar_bitmask, idx)
                else:
                    self._grammar_bitmask[idx].fill_(self._full_mask)
                    masked_ids = () if apply_bm else self._masked_reasoning_ends(req)
                    if masked_ids:
                        row = self._grammar_bitmask[idx].numpy().view(np.uint32)
                        for tid in masked_ids:
                            row[tid >> 5] &= ~np.uint32(1 << (tid & 31))
            n = len(structured_output_request_ids)
            return self._grammar_bitmask[:n].numpy()

        def clear_backend(self) -> None:
            if self.backend is not None:
                self.backend.destroy()
                self.backend = None

    class InputProcessor:
        def __init__(self, vllm_config) -> None:
            self.vllm_config = vllm_config
            self.structured_outputs_config = vllm_config.structured_outputs_config

    vllm_mod = types.ModuleType("vllm")
    v1_mod = types.ModuleType("vllm.v1")
    so_mod = types.ModuleType("vllm.v1.structured_output")
    so_types = types.ModuleType("vllm.v1.structured_output.backend_types")
    so_xgr = types.ModuleType("vllm.v1.structured_output.backend_xgrammar")
    engine_mod = types.ModuleType("vllm.v1.engine")
    input_proc_mod = types.ModuleType("vllm.v1.engine.input_processor")

    so_mod.StructuredOutputManager = StructuredOutputManager  # type: ignore[attr-defined]
    so_mod.XgrammarBackend = XgrammarBackend  # type: ignore[attr-defined]
    so_types.StructuredOutputOptions = StructuredOutputOptions  # type: ignore[attr-defined]
    so_xgr.XgrammarGrammar = XgrammarGrammar  # type: ignore[attr-defined]
    so_xgr.XgrammarBackend = XgrammarBackend  # type: ignore[attr-defined]
    input_proc_mod.InputProcessor = InputProcessor  # type: ignore[attr-defined]

    vllm_mod.v1 = v1_mod  # type: ignore[attr-defined]
    v1_mod.structured_output = so_mod  # type: ignore[attr-defined]
    v1_mod.engine = engine_mod  # type: ignore[attr-defined]
    so_mod.backend_types = so_types  # type: ignore[attr-defined]
    so_mod.backend_xgrammar = so_xgr  # type: ignore[attr-defined]
    engine_mod.input_processor = input_proc_mod  # type: ignore[attr-defined]

    modules: dict[str, Any] = {
        "vllm": vllm_mod,
        "vllm.v1": v1_mod,
        "vllm.v1.structured_output": so_mod,
        "vllm.v1.structured_output.backend_types": so_types,
        "vllm.v1.structured_output.backend_xgrammar": so_xgr,
        "vllm.v1.engine": engine_mod,
        "vllm.v1.engine.input_processor": input_proc_mod,
    }
    if xgr_mod is not None:
        modules["xgrammar"] = xgr_mod

    ecp._reset_xgr_caps_cache()
    prev_prewarmed = ecp._API_SERVER_PREWARMED
    ecp._API_SERVER_PREWARMED = False
    try:
        with patch.dict(sys.modules, modules):
            yield SimpleNamespace(
                StructuredOutputManager=StructuredOutputManager,
                XgrammarBackend=XgrammarBackend,
                XgrammarGrammar=XgrammarGrammar,
                GrammarOutput=GrammarOutput,
                InputProcessor=InputProcessor,
                compiled_schemas=compiled_schemas,
                prewarm_fills=prewarm_fills,
            )
    finally:
        ecp._reset_xgr_caps_cache()
        ecp._API_SERVER_PREWARMED = prev_prewarmed
        shm_mod.close_reader_shm_cache()


def _make_cfg(
    *,
    backend: str = "xgrammar",
    max_num_seqs: int = 64,
    vocab_size: int = 256,
    num_spec: int = 0,
    is_diffusion: bool = False,
    exec_backend: str = "uni",
    world_size: int = 1,
):
    return SimpleNamespace(
        structured_outputs_config=SimpleNamespace(backend=backend),
        model_config=SimpleNamespace(
            skip_tokenizer_init=False,
            get_vocab_size=lambda: vocab_size,
            is_diffusion=is_diffusion,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs, async_scheduling=True
        ),
        parallel_config=SimpleNamespace(
            distributed_executor_backend=exec_backend,
            world_size=world_size,
            local_world_size=world_size,
            nnodes_within_dp=1,
        ),
        num_speculative_tokens=num_spec,
    )


def _make_req(
    req_id: str,
    grammar: Any,
    *,
    reasoning_ended: bool = True,
    masked_ends: tuple[int, ...] = (),
):
    return SimpleNamespace(
        request_id=req_id,
        use_structured_output=True,
        structured_output_request=SimpleNamespace(
            grammar=grammar,
            reasoning_ended=reasoning_ended,
            masked_ends=masked_ends,
        ),
    )


def test_engine_core_patches_zero_jax_import_in_subprocess() -> None:
    """Importing engine_core_patches must not load jax, torch_tpu, torch, or layers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC_ROOT)
    env["VLLM_TARGET_DEVICE"] = "cpu"
    env["VLLM_PLUGINS"] = ""
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    code = """
import sys
import vllm_torchtpu.structured_decoding.engine_core_patches as m
assert hasattr(m, "patch_engine_core_structured_output")
assert hasattr(m, "patch_xgrammar_prewarm")
assert hasattr(m, "patch_api_server_xgrammar_prewarm")
for forbidden in ("jax", "torch_tpu", "torch", "vllm_torchtpu.layers"):
    assert forbidden not in sys.modules, f"Forbidden module loaded: {forbidden}"
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_xgrammar_version_falls_back_to_importlib_metadata() -> None:
    """When xgrammar omits __version__ (e.g. 0.2.8), fall back to package metadata."""
    xgr_no_ver, _ = _make_fake_xgrammar_module(set_dunder_version=False)
    with patch.object(importlib.metadata, "version", return_value="0.2.8"):
        assert ecp._xgrammar_version(xgr_no_ver) == "0.2.8"
    with patch.object(
        importlib.metadata,
        "version",
        side_effect=importlib.metadata.PackageNotFoundError("xgrammar"),
    ):
        assert ecp._xgrammar_version(xgr_no_ver) == "unknown"


def test_default_off_leaves_engine_core_unpatched_and_no_probe() -> None:
    """With VLLM_TPU_SD_BATCH_MATCHER unset (default False), grammar_bitmask and
    accept_tokens delegate to upstream and prewarm skips the BatchGrammarMatcher
    capability probe."""
    xgr_mod, stats = _make_fake_xgrammar_module()
    with _fake_vllm_env(xgr_mod) as env:
        ecp.patch_xgrammar_prewarm()
        shm_mod.patch_shm_bitmask_ring()
        ecp.patch_engine_core_structured_output()

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TPU_SD_BATCH_MATCHER", None)
            os.environ.pop("VLLM_TPU_SD_SHM_BITMASK", None)
            assert envs.VLLM_TPU_SD_BATCH_MATCHER is False
            assert envs.VLLM_TPU_SD_SHM_BITMASK is False

            cfg = _make_cfg(
                backend="xgrammar", max_num_seqs=32, exec_backend="mp", world_size=2
            )
            som = env.StructuredOutputManager(cfg)
            try:
                assert ecp._CACHED_XGR_CAPS is None
                assert getattr(som, "_tpu_shm_ring", None) is None

                reqs = {
                    f"r{i}": _make_req(
                        f"r{i}", env.XgrammarGrammar(256, _FakeMatcher(20 + i))
                    )
                    for i in range(20)
                }
                bm = som.grammar_bitmask(reqs, list(reqs.keys()), {})
                assert type(bm) is np.ndarray
                assert som.orig_gb_calls == 1
                assert stats["fill_chunks"] == []
                assert ecp._CACHED_XGR_CAPS is None

                matcher = _FakeMatcher(seed=7, stop_token_ids=[2])
                grammar = env.XgrammarGrammar(256, matcher)
                assert grammar.accept_tokens("r0", [10]) is True
                # Upstream path calls is_terminated() on every token.
                assert matcher.is_terminated_calls == 1
                assert not hasattr(grammar, "_tpu_stop_token_ids")
            finally:
                som.clear_backend()


def test_chunked_batch_fill_parity_thresholds_and_edge_cases() -> None:
    """Chunked BatchGrammarMatcher(max_threads=1) matches upstream bit-for-bit
    across B=8 (serial), B=64 (parallel), terminated, reasoning, and non-xgr."""
    xgr_mod, stats = _make_fake_xgrammar_module()
    with _fake_vllm_env(xgr_mod) as env:
        ecp.patch_engine_core_structured_output()

        class _NonXgrGrammar:
            def __init__(self, fill_val: int) -> None:
                self.fill_val = fill_val

            def is_terminated(self) -> bool:
                return False

            def fill_bitmask(self, bitmask: torch.Tensor, idx: int) -> None:
                bitmask[idx].fill_(self.fill_val)

        for batch_size in (8, 64):
            stats["fill_chunks"].clear()
            cfg = _make_cfg(max_num_seqs=batch_size, vocab_size=256)
            som_fast = env.StructuredOutputManager(cfg)
            som_fast.backend = env.XgrammarBackend(cfg, "tok", 256)
            som_fast.reasoner_cls = object

            som_ref = env.StructuredOutputManager(cfg)
            som_ref.backend = env.XgrammarBackend(cfg, "tok", 256)
            som_ref.reasoner_cls = object

            reqs: dict[str, Any] = {}
            req_ids: list[str] = []
            for i in range(batch_size):
                rid = f"r{i}"
                req_ids.append(rid)
                if i == 1:
                    g = env.XgrammarGrammar(256, _FakeMatcher(i + 10))
                    g._is_terminated = True
                    reqs[rid] = _make_req(rid, g)
                elif i == 2:
                    g = env.XgrammarGrammar(256, _FakeMatcher(i + 10))
                    reqs[rid] = _make_req(
                        rid, g, reasoning_ended=False, masked_ends=(3, 35)
                    )
                elif i == 3:
                    reqs[rid] = _make_req(rid, _NonXgrGrammar(777))
                else:
                    reqs[rid] = _make_req(
                        rid, env.XgrammarGrammar(256, _FakeMatcher(i + 10))
                    )

            with patch.dict(os.environ, {"VLLM_TPU_SD_BATCH_MATCHER": "1"}):
                bm_fast = som_fast.grammar_bitmask(reqs, req_ids, {})
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VLLM_TPU_SD_BATCH_MATCHER", None)
                bm_ref = som_ref.grammar_bitmask(reqs, req_ids, {})

            assert bm_fast is not None and bm_ref is not None
            assert np.array_equal(bm_fast, bm_ref)
            assert som_fast.orig_gb_calls == 0
            assert som_ref.orig_gb_calls == 1
            if batch_size < ecp._BITMASK_PARALLEL_THRESHOLD:
                assert len(stats["fill_chunks"]) == 1
            else:
                assert len(stats["fill_chunks"]) >= 2
            assert all(t == 1 for t in stats["max_threads"])
            som_fast.clear_backend()
            som_ref.clear_backend()


def test_fill_bitmask_fallbacks_spec_diffusion_kill_switch_and_missing_api() -> None:
    """Default-off, explicit 0, spec decode, diffusion, and older xgrammar fall back."""
    xgr_mod, _ = _make_fake_xgrammar_module()
    with _fake_vllm_env(xgr_mod) as env:
        ecp.patch_engine_core_structured_output()
        for kwargs, spec_arg, env_ov in (
            ({"num_spec": 2}, {}, {"VLLM_TPU_SD_BATCH_MATCHER": "1"}),
            ({"is_diffusion": True}, {}, {"VLLM_TPU_SD_BATCH_MATCHER": "1"}),
            ({}, {"r0": [5]}, {"VLLM_TPU_SD_BATCH_MATCHER": "1"}),
            ({}, {}, {"VLLM_TPU_SD_BATCH_MATCHER": "0"}),
            ({}, {}, None),
        ):
            cfg = _make_cfg(max_num_seqs=16, vocab_size=256, **kwargs)
            som = env.StructuredOutputManager(cfg)
            som.backend = env.XgrammarBackend(cfg, "tok", 256)
            reqs = {"r0": _make_req("r0", env.XgrammarGrammar(256, _FakeMatcher(1)))}
            with patch.dict(os.environ, env_ov or {}, clear=False):
                if env_ov is None:
                    os.environ.pop("VLLM_TPU_SD_BATCH_MATCHER", None)
                bm = som.grammar_bitmask(reqs, ["r0"], spec_arg)
            assert bm is not None and bm.shape == (1, 8)
            assert som.orig_gb_calls == 1
            som.clear_backend()

    # Older xgrammar lacking BatchGrammarMatcher degrades gracefully even when enabled.
    old_xgr = types.ModuleType("xgrammar")
    old_xgr.__version__ = "0.1.0-old"  # type: ignore[attr-defined]
    with _fake_vllm_env(old_xgr) as env:
        ecp.patch_engine_core_structured_output()
        cfg = _make_cfg(max_num_seqs=16, vocab_size=256)
        som = env.StructuredOutputManager(cfg)
        som.backend = env.XgrammarBackend(cfg, "tok", 256)
        reqs = {"r0": _make_req("r0", env.XgrammarGrammar(256, _FakeMatcher(11)))}
        with patch.dict(os.environ, {"VLLM_TPU_SD_BATCH_MATCHER": "1"}):
            bm = som.grammar_bitmask(reqs, ["r0"], {})
        assert bm is not None and bm.shape == (1, 8)
        assert som.orig_gb_calls == 1
        som.clear_backend()


def test_p0a_and_p0b_compose_in_both_install_orders() -> None:
    """Shm ring stays outermost whether installed before or after batch matcher."""
    for install_order in ("p0a_then_p0b", "p0b_then_p0a"):
        xgr_mod, stats = _make_fake_xgrammar_module()
        with _fake_vllm_env(xgr_mod) as env:
            if install_order == "p0a_then_p0b":
                shm_mod.patch_shm_bitmask_ring()
                ecp.patch_engine_core_structured_output()
            else:
                ecp.patch_engine_core_structured_output()
                shm_mod.patch_shm_bitmask_ring()

            cfg = _make_cfg(
                max_num_seqs=32, vocab_size=256, exec_backend="mp", world_size=2
            )
            with patch.dict(
                os.environ,
                {"VLLM_TPU_SD_SHM_BITMASK": "1", "VLLM_TPU_SD_BATCH_MATCHER": "1"},
            ):
                som = env.StructuredOutputManager(cfg)
                som.backend = env.XgrammarBackend(cfg, "tok", 256)
                reqs = {
                    f"r{i}": _make_req(
                        f"r{i}", env.XgrammarGrammar(256, _FakeMatcher(50 + i))
                    )
                    for i in range(20)
                }
                req_ids = list(reqs.keys())
                try:
                    bm = som.grammar_bitmask(reqs, req_ids, {})
                    assert isinstance(bm, shm_mod.ShmBitmaskView), install_order
                    assert len(stats["fill_chunks"]) >= 2, install_order
                    expected_word0 = 50 & 0x7FFFFFFF
                    assert int(bm[0, 0]) == expected_word0
                finally:
                    som.clear_backend()


def test_xgrammar_accept_tokens_stop_token_fast_path_and_rollback_parity() -> None:
    """Cached stop_token_ids skips is_terminated() on non-stop tokens when enabled,
    latches on stop tokens, falls back when stop_token_ids is absent, and rolls back
    on multi-token rejection identically to upstream vLLM v0.34.0."""
    xgr_mod, _ = _make_fake_xgrammar_module()
    with _fake_vllm_env(xgr_mod) as env:
        ecp.patch_engine_core_structured_output()

        with patch.dict(os.environ, {"VLLM_TPU_SD_BATCH_MATCHER": "1"}):
            # 1. Non-stop token skips is_terminated(); stop token 2 latches.
            m_normal = _FakeMatcher(seed=7, stop_token_ids=[2])
            g_normal = env.XgrammarGrammar(256, m_normal)
            assert g_normal.accept_tokens("r0", [10]) is True
            assert g_normal.num_processed_tokens == 1
            assert m_normal.is_terminated_calls == 0
            assert g_normal.accept_tokens("r0", [2]) is True
            assert g_normal._is_terminated is True
            assert m_normal.is_terminated_calls == 1
            # Already terminated returns True without invoking matcher.
            assert g_normal.accept_tokens("r0", [99]) is True
            assert g_normal.num_processed_tokens == 2

            # 2. Missing stop_token_ids falls back to is_terminated() on every token.
            m_no_stops = _FakeMatcher(seed=7, stop_token_ids=[2], expose_stop_ids=False)
            g_no_stops = env.XgrammarGrammar(256, m_no_stops)
            assert g_no_stops.accept_tokens("r1", [10]) is True
            assert m_no_stops.is_terminated_calls == 1

            # 3. Multi-token rejection rolls back all previously accepted tokens.
            m_fast = _FakeMatcher(seed=11, stop_token_ids=[2], reject_token=99)
            m_ref = _FakeMatcher(seed=11, stop_token_ids=[2], reject_token=99)
            g_fast = env.XgrammarGrammar(256, m_fast)
            g_ref = env.XgrammarGrammar(256, m_ref)

            assert g_fast.accept_tokens("r2", [10, 11, 99, 12]) is False
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TPU_SD_BATCH_MATCHER", None)
            assert g_ref.accept_tokens("r2", [10, 11, 99, 12]) is False
        assert m_fast.accepted_history == m_ref.accepted_history == []
        assert m_fast.state == m_ref.state == 11
        assert g_fast.num_processed_tokens == g_ref.num_processed_tokens == 0
        assert g_fast._is_terminated is False
        assert m_fast.rollback_calls == [2]


def test_p1_dual_process_prewarm_and_eager_caps_probe() -> None:
    """Prewarms EngineCore RuleLevelCache + APIServer validator when backend ==
    'xgrammar', leaving 'auto' lazy, and gates shm slot-0 prewarm and eager
    BatchGrammarMatcher probe on their opt-in flags."""
    xgr_mod, stats = _make_fake_xgrammar_module()
    with _fake_vllm_env(xgr_mod) as env:
        ecp.patch_xgrammar_prewarm()
        shm_mod.patch_shm_bitmask_ring()
        ecp.patch_api_server_xgrammar_prewarm()

        # 1. backend="auto" stays completely lazy in BOTH processes even if opted in.
        cfg_auto = _make_cfg(backend="auto", exec_backend="mp", world_size=2)
        with patch.dict(
            os.environ,
            {"VLLM_TPU_SD_SHM_BITMASK": "1", "VLLM_TPU_SD_BATCH_MATCHER": "1"},
        ):
            env.InputProcessor(cfg_auto)
            assert stats["from_json_schema"] == []
            som_auto = env.StructuredOutputManager(cfg_auto)
            assert som_auto.backend is None
            assert env.compiled_schemas == []
            assert getattr(som_auto, "_tpu_shm_ring", None) is None
            assert ecp._CACHED_XGR_CAPS is None

        # 2. backend="xgrammar" with flags unset (default False): warms APIServer
        #    validator + EngineCore RuleLevelCache, skips shm ring & eager probe.
        cfg_xgr = _make_cfg(
            backend="xgrammar", max_num_seqs=16, exec_backend="mp", world_size=2
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TPU_SD_SHM_BITMASK", None)
            os.environ.pop("VLLM_TPU_SD_BATCH_MATCHER", None)
            env.InputProcessor(cfg_xgr)
            env.InputProcessor(cfg_xgr)  # second init is a no-op
            assert len(stats["from_json_schema"]) == 1
            parsed = json.loads(stats["from_json_schema"][0])
            assert set(parsed["properties"].keys()) == {"s", "i", "n", "b", "a"}

            som_default = env.StructuredOutputManager(cfg_xgr)
            try:
                assert (
                    som_default.backend is not None
                    and som_default.backend_name == "xgrammar"
                )
                assert len(env.compiled_schemas) == 1
                assert len(env.prewarm_fills) == 1  # heap _grammar_bitmask only
                assert getattr(som_default, "_tpu_shm_ring", None) is None
                assert ecp._CACHED_XGR_CAPS is None
            finally:
                som_default.clear_backend()

        # 3. backend="xgrammar" with both flags enabled: also warms shm slot 0
        #    (gen stays 0) and eagerly probes BatchGrammarMatcher before req #1.
        env.compiled_schemas.clear()
        env.prewarm_fills.clear()
        with patch.dict(
            os.environ,
            {"VLLM_TPU_SD_SHM_BITMASK": "1", "VLLM_TPU_SD_BATCH_MATCHER": "1"},
        ):
            som_xgr = env.StructuredOutputManager(cfg_xgr)
            try:
                assert (
                    som_xgr.backend is not None and som_xgr.backend_name == "xgrammar"
                )
                assert len(env.compiled_schemas) == 1
                assert len(env.prewarm_fills) == 2  # heap _grammar_bitmask + shm slot 0
                ring = som_xgr._tpu_shm_ring  # type: ignore[attr-defined]
                assert ring is not None
                assert ring.publish_count == 0
                assert ring._slot_gen[0] == 0
                assert ecp._CACHED_XGR_CAPS is not None
                assert ecp._CACHED_XGR_CAPS.can_fill is True
            finally:
                som_xgr.clear_backend()
