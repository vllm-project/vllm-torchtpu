# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The interface between vLLM's engine and a megakernel program.

A program is a whole model as a handful of JAX/Pallas SPMD ops, run beside
vLLM's stock model and reading its weight arrays in place
(:meth:`ProgramFamily.share_weights`). It owns its work on the device -- KV
writes, recurrent state, sampling, speculation -- and the runner
(``megakernel.runner``) owns the vLLM contract: request lifecycle, the stock
forward of prompt rows, async output. They meet at
:meth:`MegakernelProgram.step`, which takes a :class:`StepInput` (the step's
scheduled requests as plain host data) and returns the tokens they produced.

A model architecture's programs are a :class:`ProgramFamily`, which the
backend registry (``megakernel.backend``) finds by the architecture's name.

This interface imports nothing from vLLM; a family's programs may.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/program.py``, with the pipeline-stage protocol
left out and the program families added.
"""

from __future__ import annotations

import dataclasses
import zlib
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm_torchtpu.megakernel.config import MegakernelEngineConfig


@dataclasses.dataclass(frozen=True)
class SamplingSpec:
    """The sampling parameters a program can implement in its ops."""

    temperature: float = 0.0  # <= 0: greedy
    seed: int = 0

    @classmethod
    def from_sampling_params(cls, params: Any, req_id: str) -> SamplingSpec:
        """Request ``req_id``'s vLLM ``SamplingParams``: greedy below vLLM's
        sampling epsilon (1e-5), and an unseeded request seeded from its id
        (the ops sample with a seeded generator, which every rank must agree
        on)."""
        return cls(
            temperature=float(params.temperature) if params.temperature > 1e-5 else 0.0,
            seed=int(params.seed)
            if params.seed is not None
            else zlib.crc32(req_id.encode()),
        )


GREEDY = SamplingSpec()


@dataclasses.dataclass
class RequestInput:
    """One request of a step, as the runner's persistent batch holds it
    (host data only)."""

    req_id: str
    computed: int  # tokens in the KV cache before this step
    scheduled: int  # tokens scheduled this step (0: not scheduled)
    # The request's token row (prompt, then outputs; the first num_tokens are known).
    token_ids: np.ndarray
    # tokens known (async scheduling: placeholders for outputs still on the device)
    num_tokens: int
    num_prompt_tokens: int
    # The request's block-table row in every KV cache group.
    block_tables: tuple[np.ndarray, ...]
    sampling: SamplingSpec = GREEDY
    # Where the scheduler resumed it after a prefix hit (the hit rewound by
    # the SWA replay window; -1: no replay).
    replay_start: int = -1

    @property
    def end(self) -> int:
        """Tokens in the KV cache after this step."""
        return self.computed + self.scheduled

    @property
    def partial(self) -> bool:
        """A prefill chunk that leaves known tokens unscheduled: no token this step."""
        return self.end < self.num_tokens


@dataclasses.dataclass(frozen=True)
class KVGroup:
    """One of vLLM's KV cache groups: its layers and its block size."""

    layer_names: tuple[str, ...]
    # Tokens per block-table entry, as the attention metadata builders index it.
    block_size: int
    table_width: int  # entries in a request's block-table row


@dataclasses.dataclass(frozen=True)
class Capabilities:
    """What a program supports, known from the configuration alone (the
    platform checks requests against it before any program is loaded, and
    the runner again when it admits them)."""

    # The SamplingSpec parameters ("temperature", "seed") the ops implement.
    sampling: frozenset[str]
    speculation: str | None  # the speculation method drafted in the ops, if any
    # The program computes a split step's prompt rows itself (``prefill``),
    # in place of the stock forward.
    prefills: bool = False

    def unsupported_sampling(self, params: Any) -> list[str]:
        """The parameters of vLLM ``SamplingParams`` ``params`` the ops do not
        implement (empty: the program serves the request as asked)."""
        sampled = params.temperature > 1e-5
        used = (
            ("logprobs", params.logprobs is not None),
            ("prompt_logprobs", params.prompt_logprobs is not None),
            ("structured outputs", params.structured_outputs is not None),
            (
                "presence/frequency/repetition penalties",
                params.presence_penalty != 0
                or params.frequency_penalty != 0
                or params.repetition_penalty != 1,
            ),
            ("min_p", params.min_p > 0),
            ("top_k", (params.top_k or 0) > 0),
            ("top_p", params.top_p < 1),
            ("logit_bias", bool(params.logit_bias)),
            ("allowed_token_ids", bool(params.allowed_token_ids)),
            ("bad_words", bool(params.bad_words)),
            ("min_tokens", params.min_tokens > 0),
            # A seed has no effect on a greedy request.
            (
                "seed",
                sampled and params.seed is not None and "seed" not in self.sampling,
            ),
            ("temperature", sampled and "temperature" not in self.sampling),
        )
        return [name for name, present in used if present]

    def check_sampling(self, params: Any) -> None:
        """Raise unless the ops implement every parameter ``params`` uses."""
        unsupported = self.unsupported_sampling(params)
        if unsupported:
            raise ValueError(
                "the megakernel program chooses tokens in its ops and does not "
                f"support {', '.join(unsupported)}"
            )


@dataclasses.dataclass
class StepInput:
    """Everything one step hands the program."""

    # The batch's requests in the runner's batch order (scheduled or not).
    requests: Sequence[RequestInput]
    # Requests finished or preempted since the last step: the program drops
    # their state.
    finished: Iterable[str] = ()


@dataclasses.dataclass
class StepOutput:
    """The tokens a step produced: row ``i`` of ``tokens`` (device int32
    ``[>= requests, width]``) holds request ``i``'s tokens, ``-1`` padded
    (all ``-1`` for a request that produced none: a partial prefill chunk)."""

    tokens: torch.Tensor


class MegakernelProgram(Protocol):
    """A model run as megakernel ops (see the module docstring)."""

    def bind_kv_caches(
        self, caches: Mapping[str, Any], groups: Sequence[KVGroup]
    ) -> None:
        """vLLM's allocated KV caches by layer name (as the family's
        :meth:`ProgramFamily.kv_caches` gives them) and its KV cache groups."""
        ...

    def release_kv_caches(self) -> None:
        """Drop the bound caches and everything built for their pool (a pool
        of another size binds next)."""
        ...

    def warmup(self, strict: bool = True) -> int:
        """Compile every op the program will run and run each once. Returns
        the bytes of ops reloaded on a second run (0: all stay resident
        together); ``strict`` raises instead."""
        ...

    def step(self, step_input: StepInput) -> StepOutput:
        """Run one step (see :class:`StepInput` and :class:`StepOutput`)."""
        ...

    def prefill(self, requests: Sequence[RequestInput]) -> None:
        """A split step's prompt rows in place of the stock forward (a
        program whose capabilities set ``prefills``)."""
        ...


class ProgramFamily:
    """A model architecture's megakernel programs, as the backend registry
    (``megakernel.backend``) finds them. ``loader_keys``: the
    ``--model-loader-extra-config`` keys the family takes."""

    loader_keys: frozenset[str] = frozenset()
    # The ``--flag=value`` libtpu flags the family's kernels need in
    # LIBTPU_INIT_ARGS (the backend checks them before any program loads).
    libtpu_flags: tuple[str, ...] = ()

    def capabilities(self, config: MegakernelEngineConfig) -> Capabilities:
        raise NotImplementedError

    def check_vllm_config(
        self, config: MegakernelEngineConfig, vllm_config: Any
    ) -> None:
        """Configuration checks that need the full vLLM config: raise on
        settings the programs do not support (default: none)."""
        del config, vllm_config

    def build(
        self, config: MegakernelEngineConfig, vllm_config: Any, rank: int
    ) -> MegakernelProgram:
        """The program on vLLM TP rank ``rank``."""
        raise NotImplementedError

    def register_kv_layers(self, vllm_config: Any) -> Any:
        """Build and register (``static_forward_context``) the KV cache
        layers the program needs beyond the model's own, such as a drafter's,
        which vLLM's disabled drafter would otherwise declare. The runner keeps
        the returned modules alive (default: none)."""
        del vllm_config
        return None

    def share_weights(self, program: MegakernelProgram, model: Any) -> None:
        """Hand ``program`` the stock ``model``'s weight arrays in place,
        checking their layout."""
        raise NotImplementedError(
            f"{type(self).__name__} does not share a stock model's weights"
        )

    def share_draft_weights(self, program: MegakernelProgram, draft: Any) -> None:
        """Hand ``program`` the stock ``draft`` model's weight arrays (its
        speculation beside the stock model), after :meth:`share_weights`."""
        raise NotImplementedError(
            f"{type(self).__name__} does not share a stock draft model's weights"
        )

    def release_stock(self, program: MegakernelProgram, models: Sequence[Any]) -> None:
        """Free the stock ``models``' arrays the program does not read in
        place, after :meth:`share_weights` and :meth:`share_draft_weights`
        (``Capabilities.prefills``: no stock forward runs; default: none)."""
        del program, models

    def kv_cache_spec(self, specs: dict[str, Any]) -> dict[str, Any]:
        """The model's per-layer KV cache specs as the program needs them
        allocated (default: as the model declares them)."""
        return specs

    def kv_caches(self, layers: Mapping[str, Any]) -> Mapping[str, Any]:
        """What the program binds of each attention layer that holds a KV
        cache (default: its ``kv_cache`` tensor)."""
        return {name: layer.kv_cache for name, layer in layers.items()}
