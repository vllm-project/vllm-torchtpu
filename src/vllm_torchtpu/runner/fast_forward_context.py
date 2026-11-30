# SPDX-License-Identifier: Apache-2.0
"""Wave 20 pure-host L6 lever ``fctx`` (VLLM_TPU_L6_FAST_FWD_CTX): cached vLLM
ForwardContext for steady decode steps.

``vllm.forward_context.set_forward_context`` rebuilds the same ForwardContext on
every call: DP metadata (``DPMetadata.make``) and the platform's
``set_additional_forward_context`` plus the dataclass itself. The decode worker
runs it multiple times per step (KV connector setup — critical on Disagg PD,
target forward, draft step 0, draft loop).

``fast_set_forward_context`` builds that context once per
``(id(vllm_config), num_tokens, dp_tuple)`` and on later calls installs a
shallow copy carrying the new ``attn_metadata`` with fresh ``slot_mapping``,
``additional_kwargs``, and ``dp_metadata`` containers so nothing written during
one forward leaks into the next. Batch-size tracking and any non-default kwargs
fall back cleanly to the stock path.
"""

from __future__ import annotations

import contextlib
import copy
from typing import Any

import vllm.forward_context as _fc

from vllm_torchtpu.core import l6_ab as _l6_ab

LEVER = "fctx"
_CACHE: dict[tuple, Any] = {}
_MAX = 256


def enabled() -> bool:
    """Whether call sites should use fast_set_forward_context this step."""
    return _l6_ab.on(LEVER)


def clear_cache() -> None:
    """Clear the cached forward contexts (for tests)."""
    _CACHE.clear()


def _key(
    vllm_config: Any, num_tokens: int | None, num_tokens_across_dp: Any
) -> tuple | None:
    if num_tokens_across_dp is None:
        dp = None
    elif hasattr(num_tokens_across_dp, "tolist"):
        if (
            num_tokens_across_dp.device.type != "cpu"
            or num_tokens_across_dp.numel() > 64
        ):
            return None
        dp = tuple(num_tokens_across_dp.tolist())
    else:
        return None
    return (id(vllm_config), num_tokens, dp)


@contextlib.contextmanager
def _stock(attn_metadata, vllm_config, num_tokens, num_tokens_across_dp, **kwargs):
    with _fc.set_forward_context(
        attn_metadata,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
        **kwargs,
    ):
        yield


def fast_set_forward_context(
    attn_metadata: Any,
    vllm_config: Any,
    num_tokens: int | None = None,
    num_tokens_across_dp: Any = None,
    **kwargs: Any,
):
    """Drop-in for ``set_forward_context(attn_metadata, vllm_config, num_tokens=...,
    num_tokens_across_dp=...)``; any other keyword argument takes the stock path."""
    if kwargs or getattr(_fc, "track_batchsize", False):
        return _stock(
            attn_metadata, vllm_config, num_tokens, num_tokens_across_dp, **kwargs
        )
    key = _key(vllm_config, num_tokens, num_tokens_across_dp)
    if key is None:
        _l6_ab.note(LEVER, "stock")
        return _stock(attn_metadata, vllm_config, num_tokens, num_tokens_across_dp)
    base = _CACHE.get(key)
    if base is None:
        _l6_ab.note(LEVER, "build")
        return _build_and_cache(
            key, attn_metadata, vllm_config, num_tokens, num_tokens_across_dp
        )
    _l6_ab.note(LEVER, "hit")
    return _fc.override_forward_context(_fresh(base, attn_metadata))


def _fresh(base: Any, attn_metadata: Any) -> Any:
    """Per-call shallow copy with fresh mutable containers and DPMetadata."""
    fc = copy.copy(base)
    fc.attn_metadata = attn_metadata
    fc.slot_mapping = {}
    fc.additional_kwargs = dict(base.additional_kwargs)
    if base.dp_metadata is not None:
        fc.dp_metadata = copy.copy(base.dp_metadata)
    return fc


@contextlib.contextmanager
def _build_and_cache(
    key, attn_metadata, vllm_config, num_tokens, num_tokens_across_dp
):
    with _fc.set_forward_context(
        attn_metadata,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
    ):
        fc = _fc.get_forward_context()
        if len(_CACHE) >= _MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = _fresh(fc, None)
        yield
