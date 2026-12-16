# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather paired host embedding rows without separate tensor dispatches."""

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
import torch
from numba import njit

from vllm_torchtpu.tracing.annotation import TraceAnnotation

# Up to this many rows one thread copies them. A DeepSeek-V4.1 decode step
# gathers a few hundred (token bucket x hash columns); handing half of those
# to the pool's worker cost more busy-rank time than copying them (served
# in-boot A/B together with the hash download change: -0.06 ms CPU per decode
# step). Prefill chunks keep the two-thread split.
_SERIAL_ROWS = 1024


@cache
def _gather_pool() -> ThreadPoolExecutor:
    # The caller copies one half; one persistent worker copies the other.
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram-gather")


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
    """Gather paired rows with two copy threads and compiled row copies."""
    PairedRowGather(weight, scales, raw_out, scale_out)(indices)


class PairedRowGather:
    """``gather_weight_scale`` into fixed outputs: the checks and array views of
    the tables and outputs are made once, so a decode step that refills the
    same staging buffer pays only for its indices and the row copies."""

    def __init__(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        raw_out: torch.Tensor,
        scale_out: torch.Tensor,
    ) -> None:
        tensors = (weight, scales, raw_out, scale_out)
        if any(tensor.device.type != "cpu" for tensor in tensors):
            raise ValueError("Paired host gather requires CPU tensors")
        if any(tensor.dtype != torch.uint8 for tensor in tensors):
            raise ValueError("Paired host gather requires byte tables and outputs")
        if (
            weight.ndim != 2
            or scales.ndim != 2
            or weight.shape[0] != scales.shape[0]
            or raw_out.shape[1:] != weight.shape[1:]
            or scale_out.shape != (raw_out.shape[0], scales.shape[1])
        ):
            raise ValueError("Paired host gather table and output shapes do not match")
        self.rows = raw_out.shape[0]
        # The arrays borrow these tensors' storage (_host_array).
        self._tensors = tensors
        self.weight = _table_array(weight)
        self.scales = _table_array(scales)
        self.raw_out = _host_array(raw_out, np.dtype(np.uint8))
        self.scale_out = _host_array(scale_out, np.dtype(np.uint8))

    def __call__(self, indices: torch.Tensor) -> None:
        if indices.device.type != "cpu" or indices.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "Paired host gather requires byte tables and int32/int64 indices"
            )
        if indices.ndim not in (1, 2) or indices.numel() != self.rows:
            raise ValueError("Paired host gather table and output shapes do not match")
        index_array = _host_array(
            indices, np.dtype(np.int32 if indices.dtype == torch.int32 else np.int64)
        )
        if indices.ndim == 1:
            index_array = index_array[:, None]
        with TraceAnnotation("engram::gather_weight_scale"):
            tokens, heads = index_array.shape
            if tokens < 2 or tokens * heads <= _SERIAL_ROWS:
                _gather_weight_scale(
                    self.weight, self.scales, index_array, self.raw_out, self.scale_out
                )
                return
            middle = tokens // 2
            pool = _gather_pool()
            future = pool.submit(
                _gather_weight_scale,
                self.weight,
                self.scales,
                index_array[:middle],
                self.raw_out[: middle * heads],
                self.scale_out[: middle * heads],
            )
            try:
                _gather_weight_scale(
                    self.weight,
                    self.scales,
                    index_array[middle:],
                    self.raw_out[middle * heads :],
                    self.scale_out[middle * heads :],
                )
            finally:
                # Even on failure, no writer may outlive the borrowed tensor storage.
                future.result()


# The host tables' byte arrays by (address, shape, strides): the tables are
# allocated once and every step gathers from them.
_tables: dict[tuple, np.ndarray] = {}


def _table_array(table: torch.Tensor) -> np.ndarray:
    key = (table.data_ptr(), tuple(table.shape), table.stride())
    array = _tables.get(key)
    if array is None:
        array = _tables[key] = _host_array(table, np.dtype(np.uint8))
    return array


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
