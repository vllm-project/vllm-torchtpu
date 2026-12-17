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
"""EngineCore structured-output patches.

Keep this module free of top-level ``jax``, ``torch_tpu``, ``torch``, and
``vllm`` imports so ``patch_registry.apply("engine_core")`` preserves the
zero-JAX ``EngineCore`` invariant.
"""

from __future__ import annotations

import logging
import time
from functools import wraps
from typing import Any

_logger = logging.getLogger("vllm." + __name__)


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


def patch_xgrammar_prewarm() -> None:
    """Pre-warm ``XgrammarBackend`` during ``StructuredOutputManager.__init__``.

    Only runs when ``structured_outputs_config.backend == "xgrammar"`` (never
    ``"auto"``, which must stay lazy so requests resolving to another backend
    such as ``"guidance"`` do not fail with ``VLLMValidationError``).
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _logger.info(
            "Pre-warmed XgrammarBackend (vocab_size=%d) in %.1f ms",
            vocab_size,
            elapsed_ms,
        )

    manager_cls.__init__ = init  # type: ignore[method-assign]
    manager_cls._tpu_xgrammar_prewarm_patch = True  # type: ignore[attr-defined]
