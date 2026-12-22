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
"""EngineCore and APIServer structured-output optimizations.

Implements two cleanly toggleable xgrammar optimizations without forking vLLM:
- Chunked ``xgrammar.BatchGrammarMatcher(max_threads=1)`` inside a persistent
  ``ThreadPoolExecutor`` for ``StructuredOutputManager.grammar_bitmask``
  (parallelizing at batch size >= 16 instead of upstream's 128), plus a cached
  ``stop_token_ids`` fast path on ``XgrammarGrammar.accept_tokens`` skipping
  redundant ``is_terminated()`` FFI on non-stop tokens (controlled by
  ``envs.VLLM_TPU_SD_BATCH_MATCHER``).
- Dual-process cold-start prewarm when ``structured_outputs_config.backend ==
  "xgrammar"``: eager xgrammar validation in ``APIServer``
  (``InputProcessor.__init__``) and ``XgrammarBackend`` + ``RuleLevelCache`` +
  ``/dev/shm`` ring page-fault + eager capability probe in ``EngineCore``
  (``StructuredOutputManager.__init__``).

Keep this module free of top-level ``jax``, ``torch_tpu``, ``torch``,
``vllm``, and ``xgrammar`` imports so ``patch_registry.apply("engine_core")``
preserves the zero-JAX ``EngineCore`` invariant.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import wraps
from typing import Any

from vllm_torchtpu import envs

_logger = logging.getLogger("vllm." + __name__)

# Derived scheduling constants for chunked BatchGrammarMatcher(max_threads=1).
# Measured against xgrammar 0.2.8 at 248k vocab: parallel dispatch breaks even
# below B=16 and avoids per-request GIL contention when each worker processes a
# chunk of >=8 matchers in one C++ call.
_BITMASK_PARALLEL_THRESHOLD = 16
_BITMASK_MIN_CHUNK = 8

# Covers all 6 JSON primitive rule types so xgrammar's C++ RuleLevelCache
# populates adaptive token masks across the full vocab during EngineCore startup.
_PREWARM_JSON_SCHEMA = (
    '{"type":"object","properties":{'
    '"s":{"type":"string"},'
    '"i":{"type":"integer"},'
    '"n":{"type":"number"},'
    '"b":{"type":"boolean"},'
    '"a":{"type":"array","items":{"type":"string"}}'
    "}}"
)

_API_SERVER_PREWARM_LOCK = threading.Lock()
_API_SERVER_PREWARMED = False

_THREAD_LOCAL = threading.local()
_UNSET = object()


@dataclass(frozen=True)
class _XgrBatchCaps:
    available: bool
    can_fill: bool
    batch_cls: Any = None
    version: str = "unknown"


_CAPS_LOCK = threading.Lock()
_CACHED_XGR_CAPS: _XgrBatchCaps | None = None


def _is_batch_matcher_enabled() -> bool:
    return bool(envs.VLLM_TPU_SD_BATCH_MATCHER)


def _default_fill_threads() -> int:
    # 8 workers on multi-socket TPU hosts; 4 on <=8 vCPU hosts to avoid contention.
    cpus = os.cpu_count() or 8
    return 8 if cpus >= 16 else 4


def _xgrammar_version(xgr: Any) -> str:
    ver = getattr(xgr, "__version__", None)
    if ver:
        return str(ver)
    try:
        return importlib.metadata.version("xgrammar")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _reset_xgr_caps_cache() -> None:
    """Clear cached xgrammar capability probe (for unit tests)."""
    global _CACHED_XGR_CAPS
    with _CAPS_LOCK:
        _CACHED_XGR_CAPS = None
    if hasattr(_THREAD_LOCAL, "batch_matcher"):
        delattr(_THREAD_LOCAL, "batch_matcher")
    if hasattr(_THREAD_LOCAL, "batch_cls"):
        delattr(_THREAD_LOCAL, "batch_cls")


def _probe_xgr_batch_caps() -> _XgrBatchCaps:
    global _CACHED_XGR_CAPS
    caps = _CACHED_XGR_CAPS
    if caps is not None:
        return caps
    with _CAPS_LOCK:
        if _CACHED_XGR_CAPS is not None:
            return _CACHED_XGR_CAPS
        try:
            import xgrammar as xgr
        except Exception as exc:
            _logger.warning(
                "xgrammar import unavailable during BatchGrammarMatcher probe (%s); "
                "falling back to upstream structured output path",
                exc,
            )
            _CACHED_XGR_CAPS = _XgrBatchCaps(False, False)
            return _CACHED_XGR_CAPS

        version = _xgrammar_version(xgr)
        batch_cls = getattr(xgr, "BatchGrammarMatcher", None)
        if batch_cls is None:
            _logger.warning(
                "xgrammar %s lacks BatchGrammarMatcher; falling back to upstream path",
                version,
            )
            _CACHED_XGR_CAPS = _XgrBatchCaps(False, False, version=version)
            return _CACHED_XGR_CAPS

        can_fill = False
        try:
            probe = batch_cls(max_threads=1)
            can_fill = callable(getattr(probe, "batch_fill_next_token_bitmask", None))
        except Exception as exc:
            _logger.warning(
                "xgrammar %s BatchGrammarMatcher(max_threads=1) failed (%s); "
                "disabling chunked batch_fill_next_token_bitmask",
                version,
                exc,
            )

        _CACHED_XGR_CAPS = _XgrBatchCaps(
            available=can_fill,
            can_fill=can_fill,
            batch_cls=batch_cls if can_fill else None,
            version=version,
        )
        _logger.info(
            "TPU SD BatchGrammarMatcher(max_threads=1) probe: xgrammar=%s "
            "can_fill=%s fill_threads=%d fill_threshold=%d",
            version,
            can_fill,
            _default_fill_threads(),
            _BITMASK_PARALLEL_THRESHOLD,
        )
        return _CACHED_XGR_CAPS


def _get_thread_batch_matcher(batch_cls: Any) -> Any:
    """Return a thread-local ``BatchGrammarMatcher(max_threads=1)`` instance."""
    if getattr(_THREAD_LOCAL, "batch_cls", None) is not batch_cls:
        _THREAD_LOCAL.batch_matcher = batch_cls(max_threads=1)
        _THREAD_LOCAL.batch_cls = batch_cls
    return _THREAD_LOCAL.batch_matcher


def _get_sd_executor(manager: Any, min_workers: int) -> ThreadPoolExecutor:
    executor = getattr(manager, "_tpu_sd_executor", None)
    if (
        executor is not None
        and not getattr(executor, "_shutdown", False)
        and getattr(executor, "_max_workers", 0) >= min_workers
    ):
        return executor
    # Reuse upstream executor_for_fillmask if it already exists with enough workers.
    upstream_exec = getattr(manager, "executor_for_fillmask", None)
    if (
        upstream_exec is not None
        and not getattr(upstream_exec, "_shutdown", False)
        and getattr(upstream_exec, "_max_workers", 0) >= min_workers
    ):
        return upstream_exec
    executor = ThreadPoolExecutor(
        max_workers=max(1, min_workers),
        thread_name_prefix="tpu_sd",
    )
    manager._tpu_sd_executor = executor
    return executor


def _chunk_bounds(n: int, k: int) -> list[tuple[int, int]]:
    base, rem = divmod(n, k)
    bounds: list[tuple[int, int]] = []
    start = 0
    for i in range(k):
        end = start + base + (1 if i < rem else 0)
        if end > start:
            bounds.append((start, end))
        start = end
    return bounds


def _get_cached_stop_token_ids(grammar: Any) -> frozenset[int] | None:
    """Cache ``matcher.stop_token_ids`` once per ``XgrammarGrammar``.

    Returns ``None`` if ``stop_token_ids`` is unavailable, empty, or if the
    matcher was configured with ``terminate_without_stop_token=True``, forcing
    callers back to ``matcher.is_terminated()``.
    """
    cached: Any = getattr(grammar, "_tpu_stop_token_ids", _UNSET)
    if cached is not _UNSET:
        return cached
    matcher = getattr(grammar, "matcher", None)
    if matcher is None or getattr(matcher, "terminate_without_stop_token", False):
        grammar._tpu_stop_token_ids = None
        return None
    try:
        raw_stops = getattr(matcher, "stop_token_ids", None)
        if raw_stops is None:
            result = None
        else:
            stops = frozenset(int(tok) for tok in raw_stops)
            result = stops if stops else None
    except Exception:
        result = None
    grammar._tpu_stop_token_ids = result
    return result


def _extract_max_spec_tokens(vllm_config: Any) -> int:
    num_spec = getattr(vllm_config, "num_speculative_tokens", None)
    if num_spec is not None:
        return int(num_spec)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if (
        spec_cfg is not None
        and getattr(spec_cfg, "num_speculative_tokens", None) is not None
    ):
        return int(spec_cfg.num_speculative_tokens)
    return 0


def _has_active_reasoner(manager: Any) -> bool:
    if getattr(manager, "enable_in_reasoning", False):
        return False
    return (
        getattr(manager, "reasoner_cls", None) is not None
        or getattr(manager, "reasoner", None) is not None
    )


def _wrap_grammar_bitmask_with_batch_matcher(orig_grammar_bitmask: Any) -> Any:
    @wraps(orig_grammar_bitmask)
    def grammar_bitmask_batched(
        self: Any,
        requests: Any,
        structured_output_request_ids: Any,
        scheduled_spec_decode_tokens: Any,
    ) -> Any:
        if not structured_output_request_ids:
            return None
        if not _is_batch_matcher_enabled():
            return orig_grammar_bitmask(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        vllm_config = self.vllm_config
        max_num_spec_tokens = _extract_max_spec_tokens(vllm_config)
        is_diffusion = bool(getattr(vllm_config.model_config, "is_diffusion", False))
        if max_num_spec_tokens != 0 or is_diffusion or scheduled_spec_decode_tokens:
            return orig_grammar_bitmask(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        caps = _probe_xgr_batch_caps()
        if not caps.can_fill:
            return orig_grammar_bitmask(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

        if self._grammar_bitmask is None:
            assert self.backend is not None
            max_batch_size = vllm_config.scheduler_config.max_num_seqs
            self._grammar_bitmask = self.backend.allocate_token_bitmask(max_batch_size)

        bitmask = self._grammar_bitmask
        has_reasoner = _has_active_reasoner(self)
        active_matchers: list[Any] = []
        active_indices: list[int] = []
        other_active: list[tuple[Any, int]] = []
        unconstrained: list[tuple[int, tuple[int, ...]]] = []

        for idx, req_id in enumerate(structured_output_request_ids):
            request = requests[req_id]
            sreq = request.structured_output_request
            grammar = sreq.grammar
            if not has_reasoner or getattr(sreq, "reasoning_ended", False):
                apply_bitmask = True
                masked_ids: tuple[int, ...] = ()
            else:
                apply_bitmask = (
                    self._get_constraint_bounds(request, ()).constraint_start == 0
                )
                masked_ids = (
                    () if apply_bitmask else self._masked_reasoning_ends(request)
                )

            if apply_bitmask and not grammar.is_terminated():
                if isinstance(grammar, XgrammarGrammar):
                    active_matchers.append(grammar.matcher)
                    active_indices.append(idx)
                else:
                    other_active.append((grammar, idx))
            else:
                unconstrained.append((idx, masked_ids))

        n = len(active_matchers)
        if n > 0:
            fill_threads = _default_fill_threads()
            batch_cls = caps.batch_cls
            if n < _BITMASK_PARALLEL_THRESHOLD or fill_threads <= 1:
                _get_thread_batch_matcher(batch_cls).batch_fill_next_token_bitmask(
                    active_matchers, bitmask, active_indices
                )
            else:
                k = min(
                    fill_threads,
                    max(2, (n + _BITMASK_MIN_CHUNK - 1) // _BITMASK_MIN_CHUNK),
                    n,
                )
                bounds = _chunk_bounds(n, k)
                if len(bounds) == 1:
                    _get_thread_batch_matcher(batch_cls).batch_fill_next_token_bitmask(
                        active_matchers, bitmask, active_indices
                    )
                else:
                    executor = _get_sd_executor(self, len(bounds) - 1)

                    def _fill_slice(lo: int, hi: int) -> None:
                        _get_thread_batch_matcher(
                            batch_cls
                        ).batch_fill_next_token_bitmask(
                            active_matchers[lo:hi],
                            bitmask,
                            active_indices[lo:hi],
                        )

                    futs = [
                        executor.submit(_fill_slice, lo, hi) for lo, hi in bounds[1:]
                    ]
                    lo0, hi0 = bounds[0]
                    _fill_slice(lo0, hi0)
                    for fut in futs:
                        fut.result()

        for grammar, idx in other_active:
            grammar.fill_bitmask(bitmask, idx)

        if unconstrained:
            import numpy as np

            full_mask = self._full_mask
            for idx, masked_ids in unconstrained:
                bitmask[idx].fill_(full_mask)
                if masked_ids:
                    row = bitmask[idx].numpy().view(np.uint32)
                    for token_id in masked_ids:
                        row[token_id >> 5] &= ~np.uint32(1 << (token_id & 31))

        num_masks = len(structured_output_request_ids)
        bitmask_tensor = (
            bitmask[:num_masks] if num_masks < bitmask.shape[0] else bitmask
        )
        return bitmask_tensor.numpy()

    return grammar_bitmask_batched


def patch_engine_core_structured_output() -> None:
    """Install EngineCore bitmask batching and stop-token fast path on
    ``StructuredOutputManager`` and ``XgrammarGrammar`` (idempotent, zero JAX)."""
    import vllm.v1.structured_output as structured_output_mod
    from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

    manager_cls = structured_output_mod.StructuredOutputManager
    if not manager_cls.__dict__.get("_tpu_batch_matcher_patch", False):
        # Preserve shm_bitmask_ring as the outer wrapper regardless of patch
        # installation order.
        current_gb = manager_cls.grammar_bitmask
        shm_wrap_factory = getattr(current_gb, "_tpu_shm_wrap_factory", None)
        if shm_wrap_factory is not None:
            inner_gb = getattr(current_gb, "_tpu_shm_inner", current_gb)
            batched_gb = _wrap_grammar_bitmask_with_batch_matcher(inner_gb)
            manager_cls.grammar_bitmask = shm_wrap_factory(batched_gb)  # type: ignore[method-assign]
        else:
            manager_cls.grammar_bitmask = _wrap_grammar_bitmask_with_batch_matcher(  # type: ignore[method-assign]
                current_gb
            )

        orig_clear = getattr(manager_cls, "clear_backend", None)
        if callable(orig_clear):

            @wraps(orig_clear)
            def clear_backend(self: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    return orig_clear(self, *args, **kwargs)
                finally:
                    executor = getattr(self, "_tpu_sd_executor", None)
                    if executor is not None:
                        executor.shutdown(wait=True, cancel_futures=True)
                        self._tpu_sd_executor = None

            manager_cls.clear_backend = clear_backend  # type: ignore[method-assign]

        manager_cls._tpu_batch_matcher_patch = True  # type: ignore[attr-defined]

    # Stop-token fast path for XgrammarGrammar.accept_tokens, preserving exact
    # multi-token rejection rollback from vllm v0.34.0 backend_xgrammar.py.
    if not XgrammarGrammar.__dict__.get("_tpu_stop_token_accept_patch", False):
        orig_xgr_accept = XgrammarGrammar.accept_tokens

        @wraps(orig_xgr_accept)
        def xgr_accept_tokens(self: Any, request_id: str, tokens: list[int]) -> bool:
            if not _is_batch_matcher_enabled():
                return orig_xgr_accept(self, request_id, tokens)
            if self._is_terminated:
                return True
            stop_ids = _get_cached_stop_token_ids(self)
            matcher = self.matcher
            for num_accepted, token in enumerate(tokens):
                if not matcher.accept_token(token):
                    if num_accepted:
                        matcher.rollback(num_accepted)
                        self.num_processed_tokens -= num_accepted
                        self._is_terminated = matcher.is_terminated()
                    return False
                self.num_processed_tokens += 1
                if stop_ids is None or int(token) in stop_ids:
                    self._is_terminated = matcher.is_terminated()
                    if self._is_terminated:
                        break
            return True

        XgrammarGrammar.accept_tokens = xgr_accept_tokens  # type: ignore[method-assign]
        XgrammarGrammar._tpu_stop_token_accept_patch = True  # type: ignore[attr-defined]


def patch_xgrammar_prewarm() -> None:
    """Pre-warm ``XgrammarBackend``, ``RuleLevelCache``, ``/dev/shm`` ring, and
    ``BatchGrammarMatcher`` probe during ``StructuredOutputManager.__init__``.

    Strictly gated on ``structured_outputs_config.backend == "xgrammar"``
    (never ``"auto"``, which must stay lazy for non-xgrammar backends).
    """
    import vllm.v1.structured_output as structured_output_mod

    manager_cls = structured_output_mod.StructuredOutputManager
    if manager_cls.__dict__.get("_tpu_xgrammar_prewarm_patch", False):
        return
    original_init = manager_cls.__init__

    @wraps(original_init)
    def init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, vllm_config, *args, **kwargs)
        so_cfg = getattr(vllm_config, "structured_outputs_config", None)
        model_cfg = getattr(vllm_config, "model_config", None)
        if (
            self.backend is not None
            or so_cfg is None
            or getattr(so_cfg, "backend", None) != "xgrammar"
            or model_cfg is None
            or getattr(model_cfg, "skip_tokenizer_init", False)
            or getattr(self, "tokenizer", None) is None
        ):
            return
        t0 = time.perf_counter()
        vocab_size = model_cfg.get_vocab_size()
        self.backend = structured_output_mod.XgrammarBackend(
            vllm_config,
            tokenizer=self.tokenizer,
            vocab_size=vocab_size,
        )
        self.backend_name = "xgrammar"
        if self._grammar_bitmask is None:
            max_batch_size = vllm_config.scheduler_config.max_num_seqs
            max_num_spec_tokens = _extract_max_spec_tokens(vllm_config)
            self._grammar_bitmask = self.backend.allocate_token_bitmask(
                max_batch_size * (1 + max_num_spec_tokens)
            )

        # Warm C++ RuleLevelCache for JSON primitives + bitmask fill path.
        rule_cache_warmed = False
        shm_ring_warmed = False
        compile_fn = getattr(self.backend, "compile_grammar", None)
        if callable(compile_fn):
            try:
                from vllm.v1.structured_output.backend_types import (
                    StructuredOutputOptions,
                )

                dummy_grammar = compile_fn(
                    StructuredOutputOptions.JSON, _PREWARM_JSON_SCHEMA
                )
                if self._grammar_bitmask is not None and hasattr(
                    dummy_grammar, "fill_bitmask"
                ):
                    dummy_grammar.fill_bitmask(self._grammar_bitmask, 0)
                rule_cache_warmed = True

                # Allocate and pre-fault /dev/shm ring slot 0 without advancing
                # slot generation counters.
                try:
                    from vllm_torchtpu.structured_decoding.shm_bitmask_ring import (
                        ensure_shm_ring,
                    )

                    ring = ensure_shm_ring(self)
                    if ring is not None and hasattr(dummy_grammar, "fill_bitmask"):
                        dummy_grammar.fill_bitmask(ring.slot_tensor(0), 0)
                        shm_ring_warmed = True
                except Exception as exc:
                    _logger.debug("Skipping shm ring prewarm fill: %s", exc)
            except Exception as exc:
                _logger.warning(
                    "XgrammarBackend RuleLevelCache prewarm skipped: %s", exc
                )

        if _is_batch_matcher_enabled():
            _probe_xgr_batch_caps()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _logger.info(
            "Pre-warmed XgrammarBackend (vocab_size=%d) in %.1f ms "
            "(rule_cache=%s, shm_ring=%s)",
            vocab_size,
            elapsed_ms,
            rule_cache_warmed,
            shm_ring_warmed,
        )

    manager_cls.__init__ = init  # type: ignore[method-assign]
    manager_cls._tpu_xgrammar_prewarm_patch = True  # type: ignore[attr-defined]


def patch_api_server_xgrammar_prewarm() -> None:
    """Eagerly import xgrammar and warm JSON schema validation in ``APIServer``
    during ``InputProcessor.__init__`` (``_ACTIVE`` stage).

    Workers never instantiate ``InputProcessor``, so worker RSS and JAX import
    boundaries are unaffected. Strictly gated on
    ``structured_outputs_config.backend == "xgrammar"``.
    """
    try:
        from vllm.v1.engine.input_processor import InputProcessor
    except Exception as exc:
        _logger.debug(
            "InputProcessor unavailable; skipping APIServer xgrammar prewarm (%s)",
            exc,
        )
        return

    if InputProcessor.__dict__.get("_tpu_api_xgrammar_prewarm_patch", False):
        return

    orig_init = InputProcessor.__init__

    @wraps(orig_init)
    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        global _API_SERVER_PREWARMED
        orig_init(self, *args, **kwargs)
        if _API_SERVER_PREWARMED:
            return
        so_cfg = getattr(self, "structured_outputs_config", None)
        if so_cfg is None:
            vllm_cfg = getattr(self, "vllm_config", None)
            so_cfg = getattr(vllm_cfg, "structured_outputs_config", None)
        if so_cfg is None or getattr(so_cfg, "backend", None) != "xgrammar":
            return
        with _API_SERVER_PREWARM_LOCK:
            if _API_SERVER_PREWARMED:
                return
            t0 = time.perf_counter()
            try:
                import vllm.v1.structured_output.backend_xgrammar  # noqa: F401
                import xgrammar as xgr

                grammar_cls = getattr(xgr, "Grammar", None)
                from_json_schema = getattr(grammar_cls, "from_json_schema", None)
                if callable(from_json_schema):
                    from_json_schema(_PREWARM_JSON_SCHEMA)
                _API_SERVER_PREWARMED = True
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _logger.info(
                    "Pre-warmed APIServer xgrammar validator in %.1f ms",
                    elapsed_ms,
                )
            except Exception as exc:
                _logger.warning("APIServer xgrammar prewarm skipped: %s", exc)

    InputProcessor.__init__ = init  # type: ignore[method-assign]
    InputProcessor._tpu_api_xgrammar_prewarm_patch = True  # type: ignore[attr-defined]
