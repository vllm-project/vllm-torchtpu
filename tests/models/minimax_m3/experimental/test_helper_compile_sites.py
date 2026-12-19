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
"""MiniMax M3 experimental helpers compile through `helper_compile`."""

import ast
import os
import pathlib
from types import SimpleNamespace

import torch

from tests.compilation.test_tpu_compiler import _install_fake_backend
from vllm_torchtpu.compilation import helper_cache, tpu_compiler
from vllm_torchtpu.models.minimax_m3.experimental import runner as mm_runner
from vllm_torchtpu.models.minimax_m3.experimental.sample import (
    rejection_sampler as mm_sampler,
)

_MINIMAX_DIR = pathlib.Path(mm_runner.__file__).resolve().parents[1]

_EXPECTED_HELPERS = (
    (mm_runner, "sample_from_logits_top_k", "minimax_m3_sample_from_logits_top_k"),
    (
        mm_runner,
        "compute_selected_logit_rows",
        "minimax_m3_compute_selected_logit_rows",
    ),
    (mm_runner, "synthetic_verify_head", "minimax_m3_synthetic_verify_head"),
    (
        mm_sampler,
        "_greedy_rejection_sample_with_segment",
        "minimax_m3_greedy_rejection_sample_with_segment",
    ),
    (
        mm_sampler,
        "_greedy_rejection_sample_from_argmax",
        "minimax_m3_greedy_rejection_sample_from_argmax",
    ),
    (
        mm_sampler,
        "_random_rejection_sample_with_segment",
        "minimax_m3_random_rejection_sample_with_segment",
    ),
    (
        mm_sampler,
        "synthetic_sample_rows_and_assemble",
        "minimax_m3_synthetic_sample_rows_and_assemble",
    ),
    (
        mm_sampler,
        "synthetic_verify_rows",
        "minimax_m3_synthetic_verify_rows",
    ),
    (
        mm_sampler,
        "synthetic_sample_and_assemble",
        "minimax_m3_synthetic_sample_and_assemble",
    ),
    (
        mm_sampler,
        "synthetic_verify_rows_rng",
        "minimax_m3_synthetic_verify_rows_rng",
    ),
    (
        mm_sampler,
        "synthetic_sample_and_assemble_rng",
        "minimax_m3_synthetic_sample_and_assemble_rng",
    ),
)


def _scan_compile_sites(tree: ast.Module) -> tuple[list[int], list[str]]:
    """Return `(bare_tpu_compile_lines, helper_compile_names)` in `tree`."""
    bare: list[int] = []
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Name) and dec.id == "tpu_compile") or (
                    isinstance(dec, ast.Attribute) and dec.attr == "tpu_compile"
                ):
                    bare.append(dec.lineno)
        if isinstance(node, ast.Call):
            fn = node.func
            attr = (
                fn.id
                if isinstance(fn, ast.Name)
                else fn.attr
                if isinstance(fn, ast.Attribute)
                else None
            )
            if attr == "tpu_compile":
                bare.append(node.lineno)
            elif attr == "helper_compile":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names.append(node.args[0].value)
                else:
                    names.append("")
    return bare, names


def test_scanner_flags_bare_tpu_compile():
    bare, names = _scan_compile_sites(
        ast.parse(
            "@tpu_compile\ndef a(x): return x\n"
            "b = decorators.tpu_compile(a)\n"
            "@helper_compile('minimax_m3_ok')\ndef c(x): return x\n"
            "d = helper_compile('minimax_m3_assign')(c)\n"
        )
    )
    assert len(bare) == 2
    assert names == ["minimax_m3_ok", "minimax_m3_assign"]


def test_minimax_m3_uses_helper_compile_with_unique_names():
    bare_sites: list[str] = []
    helper_names: list[str] = []
    for path in sorted(_MINIMAX_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        bare, names = _scan_compile_sites(tree)
        rel = path.relative_to(_MINIMAX_DIR).as_posix()
        bare_sites.extend(f"{rel}:{line}" for line in bare)
        helper_names.extend(names)

    assert bare_sites == [], f"Uncached tpu_compile sites remain: {bare_sites}"
    assert all(name.startswith("minimax_m3_") for name in helper_names), helper_names
    assert len(helper_names) == len(set(helper_names)), (
        f"Duplicate helper_compile names: {helper_names}"
    )
    assert set(helper_names) == {name for _, _, name in _EXPECTED_HELPERS}


def test_minimax_m3_helpers_are_fast_dispatch_wrapped():
    """Verify all 11 helpers keep fast-dispatch wrapping, including the 4
    assignment-form `helper_compile(...)(impl)` sites that the shared AST
    scanner in `tests/compilation/test_tpu_compile_sites.py` does not scan."""
    for module, attr, _ in _EXPECTED_HELPERS:
        fn = getattr(module, attr)
        state = getattr(fn, "_fast_dispatch_state", None)
        assert state is not None, f"{module.__name__}.{attr} missing fast_dispatch"
        assert not state["disabled"], f"{module.__name__}.{attr} direct dispatch off"


def test_minimax_m3_helper_caches_across_starts(tmp_path, monkeypatch):
    """A MiniMax helper persists under its `minimax_m3_*` dir and replays on
    a subsequent start without recompiling."""
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setenv("VLLM_TPU_RELOAD_COMPILED_EXECUTABLE", "0")
    monkeypatch.setattr(
        tpu_compiler,
        "compute_tpu_compilation_hash",
        lambda config, *, include_kv=True: "tpu1",
    )
    fake = _install_fake_backend(monkeypatch)
    custom_cache = tmp_path / "cache"

    cfg = SimpleNamespace(
        tpu_hash="tpu1",
        compute_hash=lambda: "cfg1-tpu1",
        compile_factors=lambda: ["cfg1-tpu1"],
        model_config=SimpleNamespace(compute_hash=lambda: "cfg1"),
        parallel_config=SimpleNamespace(
            rank=0,
            data_parallel_rank=0,
            data_parallel_index=0,
            compute_hash=lambda: "p1",
        ),
        compilation_config=SimpleNamespace(
            cache_dir=str(custom_cache),
            compute_hash=lambda: "cc1",
        ),
        cache_config=SimpleNamespace(num_gpu_blocks=None, gpu_memory_utilization=0.9),
        quant_config=None,
    )

    logits = torch.zeros(2, 8, dtype=torch.float32)
    recover_draft = torch.zeros(2, dtype=torch.int32)
    accepted_count = torch.tensor([1, 2], dtype=torch.int64)
    temperatures = torch.ones(2, 1, dtype=torch.float32)
    top_k = torch.zeros(2, 1, dtype=torch.int32)
    top_p = torch.ones(2, 1, dtype=torch.float32)
    recover_u = torch.full((2, 8), 0.5, dtype=torch.float32)
    draft_token_ids = torch.zeros(4, dtype=torch.int32)
    num_draft_tokens = torch.tensor([2, 2], dtype=torch.int32)
    segment_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    group_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int32)

    try:
        replayed_after_first = 0
        outs = []
        for idx in range(2):
            helper_cache.reset()
            helper_cache.configure(cfg)
            torch._dynamo.reset()
            outs.append(
                mm_sampler.synthetic_sample_and_assemble(
                    logits,
                    recover_draft,
                    accepted_count,
                    temperatures,
                    top_k,
                    top_p,
                    recover_u,
                    draft_token_ids,
                    num_draft_tokens,
                    segment_ids,
                    group_indices,
                    2,
                )
            )
            if idx == 0:
                replayed_after_first = len(fake.replayed)

        assert len(fake.compiled) == 1
        assert len(fake.replayed) == replayed_after_first + 1
        assert outs[1] == fake.replayed[-1]
        (digest,) = os.listdir(custom_cache / "tpu_helper_cache")
        saved_dir = (
            custom_cache
            / "tpu_helper_cache"
            / digest
            / "rank_0_0"
            / "minimax_m3_synthetic_sample_and_assemble"
        )
        assert len(os.listdir(saved_dir)) == 1
    finally:
        helper_cache.reset()
        torch._dynamo.reset()
