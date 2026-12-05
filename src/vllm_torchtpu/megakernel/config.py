# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Megakernel configuration, whatever the model.

* :class:`MegakernelEngineConfig` is what vLLM's configuration fixes for a
  program, as plain values (:meth:`MegakernelEngineConfig.from_vllm_config`).
* The kernel config: each model's megakernels have their own kernel settings,
  baked into every op's trace. The model records its config here when it
  installs it (:func:`set_active_kernel_config`), so the model-agnostic layers
  (``bridge``'s export-cache keys) can key on it without knowing the model.
  One model runs per process, so there is one active config.

No vLLM or torch imports: model kernel configs import this module, and they
stay free of both.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/config.py``, with the Kimi-K3 fields replaced
by the family's loader options.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, Protocol

from vllm_torchtpu.megakernel import backend


@dataclasses.dataclass(frozen=True)
class MegakernelEngineConfig:
    """What vLLM's configuration fixes for a program, as plain values (the
    same on every rank), from :meth:`from_vllm_config`."""

    architecture: str  # the model architecture (``backend.FAMILIES``)
    tensor_parallel_size: int
    max_num_seqs: int
    max_model_len: int
    max_num_batched_tokens: int
    decode_context_parallel_size: int = 1
    enable_expert_parallel: bool = False
    # The speculative config's method (None: no speculation).
    speculative_method: str | None = None
    num_speculative_tokens: int = 0
    synthetic_acceptance_rates: tuple[float, ...] | None = None
    # The --model-loader-extra-config (validated against the family's
    # ``loader_keys``): the model's own options.
    loader_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> MegakernelEngineConfig:
        """The configuration ``vllm_config`` fixes (raises when it does not
        select the megakernel backend)."""
        if not backend.selected(vllm_config):
            raise ValueError(
                "the megakernel backend is not selected (--load-format megakernel)"
            )
        parallel, scheduler = vllm_config.parallel_config, vllm_config.scheduler_config
        spec = vllm_config.speculative_config
        return cls(
            architecture=backend.architecture(vllm_config),
            tensor_parallel_size=int(parallel.tensor_parallel_size),
            decode_context_parallel_size=int(parallel.decode_context_parallel_size),
            enable_expert_parallel=bool(parallel.enable_expert_parallel),
            max_num_seqs=int(scheduler.max_num_seqs),
            max_model_len=int(vllm_config.model_config.max_model_len),
            max_num_batched_tokens=int(scheduler.max_num_batched_tokens),
            speculative_method=str(spec.method) if spec is not None else None,
            num_speculative_tokens=int(spec.num_speculative_tokens)
            if spec is not None
            else 0,
            synthetic_acceptance_rates=tuple(spec.synthetic_acceptance_rates)
            if spec is not None and spec.rejection_sample_method == "synthetic"
            else None,
            loader_options=backend.loader_options(vllm_config),
        )


class KernelConfig(Protocol):
    """A model's kernel settings."""

    def key(self) -> str:
        """A stable digest of the settings, for caches of compiled kernels."""
        ...


_ACTIVE: KernelConfig | None = None


def set_active_kernel_config(config: KernelConfig) -> None:
    """Record the process's kernel config (the model's install does it)."""
    global _ACTIVE
    _ACTIVE = config


def get_active_kernel_config() -> KernelConfig | None:
    """The active model's kernel config (None: none is installed)."""
    return _ACTIVE
