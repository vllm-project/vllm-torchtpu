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
"""Unit tests for EngineCore structured-output prewarm patches."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_torchtpu.structured_decoding import engine_core_patches as ecp

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"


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
assert hasattr(m, "patch_xgrammar_prewarm")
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


def test_patch_xgrammar_prewarm_strictly_gated_on_xgrammar() -> None:
    """Prewarms XgrammarBackend only when backend == 'xgrammar', leaving 'auto' lazy."""
    built: list[int] = []
    allocated: list[int] = []

    class _FakeXgrammarBackend:
        def __init__(self, vllm_config, tokenizer, vocab_size: int) -> None:
            built.append(vocab_size)
            self.vocab_size = vocab_size

        def allocate_token_bitmask(self, max_rows: int) -> torch.Tensor:
            allocated.append(max_rows)
            return torch.zeros(
                (max_rows, (self.vocab_size + 31) // 32), dtype=torch.int32
            )

        def destroy(self) -> None:
            pass

    class _FakeSOM:
        def __init__(self, vllm_config) -> None:
            self.vllm_config = vllm_config
            self.backend = None
            self.backend_name = None
            self._grammar_bitmask = None
            self.tokenizer = (
                None if vllm_config.model_config.skip_tokenizer_init else "tok"
            )

    fake_vllm = types.ModuleType("vllm")
    fake_v1 = types.ModuleType("vllm.v1")
    fake_so = types.ModuleType("vllm.v1.structured_output")
    fake_so.StructuredOutputManager = _FakeSOM  # type: ignore[attr-defined]
    fake_so.XgrammarBackend = _FakeXgrammarBackend  # type: ignore[attr-defined]
    fake_vllm.v1 = fake_v1  # type: ignore[attr-defined]
    fake_v1.structured_output = fake_so  # type: ignore[attr-defined]

    def _cfg(backend: str, *, skip_tok: bool = False, num_spec: int = 0):
        return SimpleNamespace(
            structured_outputs_config=SimpleNamespace(backend=backend),
            model_config=SimpleNamespace(
                skip_tokenizer_init=skip_tok,
                get_vocab_size=lambda: 256,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=16),
            num_speculative_tokens=num_spec,
        )

    with patch.dict(
        sys.modules,
        {
            "vllm": fake_vllm,
            "vllm.v1": fake_v1,
            "vllm.v1.structured_output": fake_so,
        },
    ):
        ecp.patch_xgrammar_prewarm()
        # Idempotent second call.
        ecp.patch_xgrammar_prewarm()

        som_auto = _FakeSOM(_cfg("auto"))
        assert som_auto.backend is None
        assert som_auto._grammar_bitmask is None
        assert built == []

        som_skip = _FakeSOM(_cfg("xgrammar", skip_tok=True))
        assert som_skip.backend is None
        assert built == []

        som_xgr = _FakeSOM(_cfg("xgrammar", num_spec=2))
        assert isinstance(som_xgr.backend, _FakeXgrammarBackend)
        assert som_xgr.backend_name == "xgrammar"
        assert som_xgr._grammar_bitmask is not None
        assert som_xgr._grammar_bitmask.shape == (48, 8)
        assert built == [256]
        assert allocated == [48]
