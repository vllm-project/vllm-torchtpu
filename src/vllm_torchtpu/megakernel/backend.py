# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selecting the megakernel backend from vLLM's configuration::

    --load-format megakernel \\
    --model-loader-extra-config '{"prefill": true}'

The model's architecture selects its program family (:data:`FAMILIES`, a
``program.ProgramFamily``), which takes the ``--model-loader-extra-config``
keys of its ``loader_keys``. The backend serves aggregate engines only (no KV
transfer config); the worker then builds ``MegakernelModelRunner``.

The platform calls :func:`capabilities` while vLLM configures, and the
scheduler patches call :func:`selected`: this module imports nothing heavy,
and a family module imports its program's modules only when it builds one.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/backend.py``, with the Kimi-K3 options moved
behind the per-architecture families.
"""

from __future__ import annotations

import importlib
import shlex
from typing import TYPE_CHECKING, Any

from vllm_torchtpu import envs

if TYPE_CHECKING:
    from vllm_torchtpu.megakernel.program import Capabilities, ProgramFamily

LOAD_FORMAT = "megakernel"
# Model architectures with megakernel programs: the module whose ``FAMILY``
# builds them, imported on first use.
FAMILIES: dict[str, str] = {
    "DeepseekV41ForCausalLM": "vllm_torchtpu.megakernel.deepseek_v41.program",
}


def architecture(vllm_config: Any) -> str:
    """The model's architecture that has a program family (raises if none)."""
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or []
    for name in architectures:
        if name in FAMILIES:
            return name
    raise ValueError(
        f"no megakernel program for {architectures}; supported: {list(FAMILIES)}"
    )


def family(vllm_config: Any) -> ProgramFamily:
    """The program family of the model ``vllm_config`` serves."""
    return importlib.import_module(FAMILIES[architecture(vllm_config)]).FAMILY


def selected(vllm_config: Any) -> bool:
    """Whether the backend is selected (``--load-format megakernel``).
    Raises on a configuration the backend can't serve."""
    load_config = getattr(vllm_config, "load_config", None)
    if getattr(load_config, "load_format", None) != LOAD_FORMAT:
        return False
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise NotImplementedError(
            "the megakernel backend serves aggregate engines only: remove "
            "--kv-transfer-config"
        )
    _loader_config(vllm_config)
    return True


def _loader_config(vllm_config: Any) -> dict:
    """The validated ``--model-loader-extra-config``."""
    value = vllm_config.load_config.model_loader_extra_config or {}
    if not isinstance(value, dict):
        raise ValueError(
            "--load-format megakernel takes --model-loader-extra-config as a "
            'dict, e.g. {"prefill": true}'
        )
    keys = family(vllm_config).loader_keys
    unknown = set(value) - keys
    if unknown:
        raise ValueError(
            f"--model-loader-extra-config for the {architecture(vllm_config)} "
            f"megakernel takes {sorted(keys)}, not {sorted(unknown)}"
        )
    return value


def loader_options(vllm_config: Any) -> dict:
    """The ``--model-loader-extra-config`` (validated)."""
    if not selected(vllm_config):
        raise ValueError("the megakernel backend is not selected (--load-format)")
    return dict(_loader_config(vllm_config))


def capabilities(vllm_config: Any) -> Capabilities | None:
    """The selected program's ``Capabilities`` (None: backend not selected).
    Raises on a parallel or speculative configuration no program serves."""
    if not selected(vllm_config):
        return None
    from vllm_torchtpu.megakernel.config import MegakernelEngineConfig

    config = MegakernelEngineConfig.from_vllm_config(vllm_config)
    spec = vllm_config.speculative_config
    if getattr(spec, "num_speculative_tokens_per_batch_size", None):
        raise NotImplementedError(
            "megakernel programs draft a fixed number of tokens at every batch "
            "size: remove num_speculative_tokens_per_batch_size from "
            "--speculative-config"
        )
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "megakernel programs do not run as pipeline stages; "
            "use --pipeline-parallel-size 1"
        )
    if vllm_config.parallel_config.data_parallel_size > 1:
        raise NotImplementedError(
            "a megakernel program spans the engine's devices; use "
            "--data-parallel-size 1"
        )
    program_family = family(vllm_config)
    _check_libtpu_flags(program_family.libtpu_flags)
    caps = program_family.capabilities(config)
    program_family.check_vllm_config(config, vllm_config)
    if (
        config.speculative_method is not None
        and config.speculative_method != caps.speculation
    ):
        supported = caps.speculation or "no speculative decoding"
        raise NotImplementedError(
            f"the {config.architecture} megakernel drafts with {supported}, not "
            f"--speculative-config method {config.speculative_method!r}"
        )
    return caps


def _check_libtpu_flags(required: tuple[str, ...]) -> None:
    """Raise unless LIBTPU_INIT_ARGS sets every ``--flag=value`` of
    ``required`` (the last setting of a flag wins, as in libtpu)."""
    flags = dict(
        token.split("=", 1)
        for token in shlex.split(envs.LIBTPU_INIT_ARGS)
        if token.startswith("--") and "=" in token
    )
    present = {f"{flag}={value}" for flag, value in flags.items()}
    missing = [flag for flag in required if flag not in present]
    if missing:
        raise ValueError(
            "the megakernel program needs LIBTPU_INIT_ARGS to include "
            + " ".join(missing)
        )
