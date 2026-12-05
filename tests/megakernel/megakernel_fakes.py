# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fakes for megakernel serving tests: a program family the backend registry
finds by module path (``FAMILY``), the program it builds, and the slice of
vLLM's configuration the backend reads."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.program import (
    Capabilities,
    ProgramFamily,
    StepInput,
    StepOutput,
)

ARCHITECTURE = "FakeMegakernelForCausalLM"


class FakeProgram:
    """Records what the runner hands it; each step returns one token a row."""

    def __init__(self, config: Any, rank: int) -> None:
        self.config, self.rank = config, rank
        self.calls: list[str] = []
        self.steps: list[StepInput] = []
        self.caches: Any = None
        self.groups: Any = None
        self.prefills: list[list] = []

    def bind_kv_caches(self, caches, groups) -> None:
        self.calls.append("bind_kv_caches")
        self.caches, self.groups = dict(caches), list(groups)

    def release_kv_caches(self) -> None:
        self.calls.append("release_kv_caches")
        self.caches, self.groups = None, None

    def warmup(self, strict: bool = True) -> int:
        self.calls.append("warmup")
        return 0

    def prefill(self, requests) -> None:
        self.prefills.append(list(requests))

    def step(self, step_input: StepInput) -> StepOutput:
        self.steps.append(step_input)
        rows = len(step_input.requests)
        return StepOutput(torch.arange(rows, dtype=torch.int32).reshape(rows, 1))


class FakeFamily(ProgramFamily):
    """Samples temperature rows and drafts with ``dspark``."""

    loader_keys = frozenset({"load_format", "fake_option"})

    def capabilities(self, config):
        return Capabilities(sampling=frozenset({"temperature"}), speculation="dspark")

    def share_weights(self, program, model):
        program.calls.append(("share_weights", model))

    def build(self, config, vllm_config, rank):
        return FakeProgram(config, rank)

    def kv_cache_spec(self, specs):
        return {name: ("allocated", spec) for name, spec in specs.items()}

    def kv_caches(self, layers):
        return {name: ("bound", layer.kv_cache) for name, layer in layers.items()}

    def register_kv_layers(self, vllm_config):
        return ("draft layers of", vllm_config)


FAMILY = FakeFamily()


def register(monkeypatch) -> None:
    """Make :data:`ARCHITECTURE` a megakernel architecture with ``FAMILY``."""
    monkeypatch.setitem(backend.FAMILIES, ARCHITECTURE, __name__)


def vllm_config(
    *,
    kv_role: str | None = None,
    load_format: str = "megakernel",
    extra: dict | None = None,
    architectures: tuple[str, ...] = (ARCHITECTURE,),
    tensor_parallel_size: int = 8,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    speculative: dict | None = None,
) -> Any:
    """The parts of a ``VllmConfig`` the megakernel backend reads."""
    kv = (
        None
        if kv_role is None
        else SimpleNamespace(
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    )
    spec = None
    if speculative is not None:
        spec = SimpleNamespace(
            method=speculative["method"],
            model=speculative.get("model"),
            num_speculative_tokens=speculative.get("num_speculative_tokens", 3),
            num_speculative_tokens_per_batch_size=None,
            rejection_sample_method="standard",
            synthetic_acceptance_rates=None,
        )
    return SimpleNamespace(
        load_config=SimpleNamespace(
            load_format=load_format,
            model_loader_extra_config={} if extra is None else extra,
        ),
        kv_transfer_config=kv,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=list(architectures)),
            max_model_len=4096,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=16, max_num_batched_tokens=512, async_scheduling=True
        ),
        cache_config=SimpleNamespace(block_size=256, cache_dtype="fp8"),
        speculative_config=spec,
    )
