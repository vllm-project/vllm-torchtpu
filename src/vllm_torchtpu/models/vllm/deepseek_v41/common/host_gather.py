# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather paired host embedding rows without separate tensor dispatches."""

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor, wait
from functools import cache

import numpy as np
import torch
from numba import njit

from vllm_torchtpu import envs

# Decode-sized steps (fewer tokens) copy every row on the calling thread; larger
# steps split the rows across the copy pool. Not a measured crossover: splitting
# saves ~2 us per token (~4 us per row copied) against a ~0.15 ms wake-up.
_POOL_MIN_TOKENS = 128


@cache
def _gather_pool() -> ThreadPoolExecutor:
    # The caller copies the last token range; persistent workers copy the rest.
    # A gather of fewer tokens than threads submits fewer ranges to this pool.
    return ThreadPoolExecutor(
        max_workers=envs.VLLM_TPU_ENGRAM_GATHER_THREADS - 1,
        thread_name_prefix="engram-gather",
    )


os.register_at_fork(after_in_child=_gather_pool.cache_clear)


@njit(nogil=True, cache=True)
def _gather_weight_scale(
    weight: np.ndarray,
    scales: np.ndarray,
    indices: np.ndarray,
    raw_out: np.ndarray,
    scale_out: np.ndarray,
) -> None:
    for token in range(indices.shape[0]):
        for head in range(indices.shape[1]):
            # Keep address arithmetic wide even when stored row IDs are int32.
            row = np.int64(indices[token, head])
            if row < 0 or row >= weight.shape[0]:
                raise IndexError("Engram row index is outside the host table")
            i = token * indices.shape[1] + head
            for j in range(weight.shape[1]):
                raw_out[i, j] = weight[row, j]
            for j in range(scales.shape[1]):
                scale_out[i, j] = scales[row, j]


def gather_weight_scale(
    weight: torch.Tensor,
    scales: torch.Tensor,
    indices: torch.Tensor,
    raw_out: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    """Gather paired rows over VLLM_TPU_ENGRAM_GATHER_THREADS copy threads."""
    tensors = (weight, scales, indices, raw_out, scale_out)
    if any(tensor.device.type != "cpu" for tensor in tensors):
        raise ValueError("Paired host gather requires CPU tensors")
    if indices.dtype not in (torch.int32, torch.int64) or any(
        tensor.dtype != torch.uint8 for tensor in (weight, scales, raw_out, scale_out)
    ):
        raise ValueError(
            "Paired host gather requires byte tables and int32/int64 indices"
        )
    if (
        weight.ndim != 2
        or scales.ndim != 2
        or indices.ndim not in (1, 2)
        or weight.shape[0] != scales.shape[0]
        or raw_out.shape != (indices.numel(), weight.shape[1])
        or scale_out.shape != (indices.numel(), scales.shape[1])
    ):
        raise ValueError("Paired host gather table and output shapes do not match")
    index_array = _host_array(
        indices, np.dtype(np.int32 if indices.dtype == torch.int32 else np.int64)
    )
    if indices.ndim == 1:
        index_array = index_array[:, None]
    with torch.profiler.record_function("engram::gather_weight_scale"):
        weight_array = _host_array(weight, np.dtype(np.uint8))
        scale_array = _host_array(scales, np.dtype(np.uint8))
        raw_array = _host_array(raw_out, np.dtype(np.uint8))
        scale_out_array = _host_array(scale_out, np.dtype(np.uint8))
        tokens, heads = index_array.shape
        parts = min(envs.VLLM_TPU_ENGRAM_GATHER_THREADS, tokens)
        min_tokens = _POOL_MIN_TOKENS if envs.VLLM_TPU_ENGRAM_ROUND_TRIP_TRIM else 2
        if parts < 2 or tokens < min_tokens:
            _gather_weight_scale(
                weight_array, scale_array, index_array, raw_array, scale_out_array
            )
            return
        # Contiguous token ranges; 2 parts split at tokens // 2.
        bounds = [tokens * part // parts for part in range(parts + 1)]
        pool = _gather_pool()
        futures = []
        try:
            # Submitted inside the try: a failed submit still waits for the
            # ranges already running.
            for start, end in zip(bounds[:-2], bounds[1:-1]):
                futures.append(
                    pool.submit(
                        _gather_weight_scale,
                        weight_array,
                        scale_array,
                        index_array[start:end],
                        raw_array[start * heads : end * heads],
                        scale_out_array[start * heads : end * heads],
                    )
                )
            _gather_weight_scale(
                weight_array,
                scale_array,
                index_array[bounds[-2] :],
                raw_array[bounds[-2] * heads :],
                scale_out_array[bounds[-2] * heads :],
            )
        finally:
            # Even on failure, no writer may outlive the borrowed tensor storage.
            wait(futures)
        for future in futures:
            future.result()


def _host_array(tensor: torch.Tensor, dtype: np.dtype) -> np.ndarray:
    # Tensor.numpy() emits detach/to events. Arguments keep this borrowed
    # storage alive until the synchronous, GIL-releasing gather returns.
    strides = tuple(stride * dtype.itemsize for stride in tensor.stride())
    span = (
        sum((size - 1) * stride for size, stride in zip(tensor.shape, strides))
        + dtype.itemsize
        if tensor.numel()
        else 0
    )
    storage = (ctypes.c_uint8 * span).from_address(tensor.data_ptr())
    return np.ndarray(tensor.shape, dtype=dtype, buffer=storage, strides=strides)
