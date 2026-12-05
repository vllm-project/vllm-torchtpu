# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small helpers shared by the kernel modules."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax


def round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def dot_f32(a, b):
    """``a @ b`` of two 2-D operands, accumulated and returned in FP32."""
    return lax.dot_general(
        a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )


def strip_prefix(refs: dict, prefix: str) -> dict:
    """The entries of ``refs`` whose names start with ``prefix``, without it."""
    return {k[len(prefix) :]: v for k, v in refs.items() if k.startswith(prefix)}


def add_prefix(refs: dict, prefix: str) -> dict:
    return {prefix + k: v for k, v in refs.items()}
