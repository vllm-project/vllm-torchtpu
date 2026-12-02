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
"""Optional lazy dispatch bridge to Tokamax Pallas TPU kernels."""

from __future__ import annotations

import enum
import functools
import importlib
import inspect
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MIN_TOKAMAX_RPA_VMEM_BYTES = 60 * 1024 * 1024


def _floor_pow2(x: int) -> int:
    return 1 << (x.bit_length() - 1)


def _install_pltpu_compat() -> None:
    """Install minimal jax.experimental.pallas.tpu shims for JAX 0.11.x."""
    from jax.experimental.pallas import tpu as pltpu

    if not hasattr(pltpu, "PipelineStep"):
        setattr(pltpu, "PipelineStep", object)
    if not hasattr(pltpu, "annotate"):
        setattr(pltpu, "annotate", lambda ref, *a, **kw: ref)


def _tpu7x_prefill_block_sizes(tokamax_configs: Any, num_q_heads: int) -> Any:
    """Return TPU v7x prefill block sizes for Tokamax Batched RPA."""
    if num_q_heads <= 32:
        budget = _floor_pow2(8192 // num_q_heads)
        batch_size = 2 if budget >= 512 else 1
        bq_sz = min(1024, budget // batch_size)
        bq_c_sz = min(bq_sz, 128, max(32, _floor_pow2(512 // num_q_heads)))
        return tokamax_configs.BlockSizes(
            bq_sz=bq_sz,
            bq_c_sz=bq_c_sz,
            bkv_sz=512,
            batch_size=batch_size,
        )
    return tokamax_configs.BlockSizes(
        bq_sz=128,
        bq_c_sz=64,
        bkv_sz=512,
        batch_size=2,
    )


def _convert_arg(tokamax_configs: Any, value: Any) -> Any:
    """Convert vllm-torchtpu enum/BlockSizes values to Tokamax equivalents."""
    if isinstance(value, enum.Enum) and hasattr(tokamax_configs, type(value).__name__):
        return getattr(tokamax_configs, type(value).__name__)[value.name]
    if type(value).__name__ == "BlockSizes" and hasattr(tokamax_configs, "BlockSizes"):
        return tokamax_configs.BlockSizes(
            bq_sz=value.bq_sz,
            bq_c_sz=getattr(value, "bq_c_sz", value.bq_sz),
            bkv_sz=value.bkv_sz,
            batch_size=value.batch_size,
        )
    return value


@functools.lru_cache(maxsize=1)
def _import_tokamax_rpa() -> tuple[Any, Any, frozenset[str], frozenset[str]]:
    """Lazily import Tokamax Batched RPA modules and cache accepted kwargs."""
    _install_pltpu_compat()
    try:
        configs = importlib.import_module("tokamax._src.ops.batched_rpa.kernel.configs")
        wrapper = importlib.import_module("tokamax._src.ops.batched_rpa.kernel.wrapper")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "TPU_BATCHED_RPA_IMPL=tokamax requires the optional 'tokamax' "
            "package to be installed."
        ) from exc
    shape_kw = frozenset(inspect.signature(wrapper.get_kv_cache_shape).parameters)
    rpa_kw = frozenset(inspect.signature(wrapper.ragged_paged_attention).parameters)
    return configs, wrapper, shape_kw, rpa_kw


def tokamax_get_kv_cache_shape(*args: Any, **kwargs: Any) -> tuple[int, ...]:
    """Dispatch `get_kv_cache_shape` to Tokamax Batched RPA."""
    tokamax_configs, tokamax_wrapper, valid_kw, _ = _import_tokamax_rpa()
    conv_args = [_convert_arg(tokamax_configs, a) for a in args]
    conv_kw = {
        k: _convert_arg(tokamax_configs, v)
        for k, v in kwargs.items()
        if k in valid_kw
    }
    return tuple(tokamax_wrapper.get_kv_cache_shape(*conv_args, **conv_kw))


def tokamax_ragged_paged_attention(
    queries: Any,
    keys: Any,
    values: Any,
    kv_cache: Any,
    kv_lens: Any,
    page_indices: Any,
    cu_q_lens: Any,
    distribution: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Dispatch `ragged_paged_attention` to Tokamax Batched RPA.

    Forwards optional ``prepared_inputs`` and ``return_raw_output`` kwargs when
    supported by the installed Tokamax wrapper so callers such as fused QKV/out
    projection blocks can reuse this entry point directly.
    """
    tokamax_configs, tokamax_wrapper, _, valid_kw = _import_tokamax_rpa()
    conv_args = [_convert_arg(tokamax_configs, a) for a in args]
    conv_kw = {
        k: _convert_arg(tokamax_configs, v)
        for k, v in kwargs.items()
        if k in valid_kw
    }

    num_q_heads = queries.shape[1]
    if "prefill_block_sizes" in valid_kw and conv_kw.get("prefill_block_sizes") is None:
        conv_kw["prefill_block_sizes"] = _tpu7x_prefill_block_sizes(
            tokamax_configs, num_q_heads
        )
    if (
        conv_kw.get("vmem_limit_bytes") is not None
        and conv_kw["vmem_limit_bytes"] < _MIN_TOKAMAX_RPA_VMEM_BYTES
    ):
        conv_kw["vmem_limit_bytes"] = _MIN_TOKAMAX_RPA_VMEM_BYTES

    logger.info_once(
        "tokamax_bridge: dispatching Batched RPA to Tokamax "
        "(q=%s/%s, kv=%s/%s, prepared_inputs=%s, return_raw_output=%s, prefill=%s)",
        tuple(queries.shape),
        str(queries.dtype),
        tuple(kv_cache.shape),
        str(kv_cache.dtype),
        conv_kw.get("prepared_inputs") is not None,
        bool(conv_kw.get("return_raw_output", False)),
        repr(conv_kw.get("prefill_block_sizes")),
    )

    return tokamax_wrapper.ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        *conv_args,
        **conv_kw,
    )


@functools.lru_cache(maxsize=1)
def _import_tokamax_gdn() -> tuple[Any, Any, frozenset[str]]:
    """Lazily import Tokamax Conv1D-GDN modules and cache accepted kwargs."""
    _install_pltpu_compat()
    try:
        config = importlib.import_module(
            "tokamax._src.ops.causal_conv1d_gated_delta_rule.config"
        )
        wrapper = importlib.import_module(
            "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
        )
    except ModuleNotFoundError as exc:
        raise ImportError(
            "TPU_GDN_IMPL=tokamax requires the optional 'tokamax' package "
            "to be installed."
        ) from exc
    valid_kw = frozenset(inspect.signature(wrapper.fused_conv1d_gdn).parameters)
    return config, wrapper, valid_kw


def tokamax_fused_conv1d_gdn(
    qkv: Any,
    b: Any,
    a: Any,
    states: Any,
    conv_weight: Any,
    conv_bias: Any,
    a_log: Any,
    dt_bias: Any,
    query_start_loc: Any,
    state_indices: Any,
    distribution: Any,
    seq_lens: Any,
    read_offsets: Any = None,
    ckpt_indices: Any = None,
    **kwargs: Any,
) -> Any:
    """Dispatch `fused_conv1d_gdn` to Tokamax `causal_conv1d_gated_delta_rule`.

    Accepts vllm-torchtpu's positional ``(read_offsets, ckpt_indices)`` after
    ``seq_lens`` and forwards them by keyword so Tokamax's optional
    ``read_state_indices`` parameter is never shifted.
    """
    tokamax_gdn_config, tokamax_gdn_wrapper, valid_kw = _import_tokamax_gdn()
    call_kw: dict[str, Any] = {}
    if read_offsets is not None and "read_offsets" in valid_kw:
        call_kw["read_offsets"] = read_offsets
    if ckpt_indices is not None and "ckpt_indices" in valid_kw:
        call_kw["ckpt_indices"] = ckpt_indices
    for k, v in kwargs.items():
        if k in valid_kw:
            call_kw[k] = _convert_arg(tokamax_gdn_config, v)

    logger.info_once(
        "tokamax_bridge: dispatching Conv1D-GDN to Tokamax "
        "(qkv=%s/%s, n_kq=%s, n_v=%s, split_states=%s, recurrent_dtype=%s)",
        tuple(qkv.shape),
        str(qkv.dtype),
        call_kw.get("n_kq"),
        call_kw.get("n_v"),
        isinstance(states, tuple),
        str(call_kw.get("recurrent_dtype")),
    )

    return tokamax_gdn_wrapper.fused_conv1d_gdn(
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        **call_kw,
    )
