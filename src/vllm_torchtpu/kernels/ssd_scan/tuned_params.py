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
"""Statically tuned block sizes and VMEM budgets for fused SSD-3 Pallas kernels."""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

MIB = 1024 * 1024


@dataclass(frozen=True)
class TuningKey:
    """Static inputs that determine the fastest SSD-3 Pallas kernel tiling."""

    device_kind: str
    case: str  # "decode" or "prefill"
    num_heads: int
    head_dim: int
    d_state: int
    mimo_rank: int
    is_mimo: bool
    input_dtype: str
    rec_dtype: str
    chunk_size: int = 0
    batch_size: int = 0


@dataclass(frozen=True)
class TunableParams:
    """Tunable Pallas tiling and compiler parameters for SSD-3 kernels."""

    head_block: int
    vmem_limit_bytes: int | None = None


def _ssd3_decode_key(
    *,
    device_kind: str = "TPU7x",
    num_heads: int,
    head_dim: int = 64,
    d_state: int = 128,
    mimo_rank: int = 1,
    is_mimo: bool = False,
    input_dtype: str = "bfloat16",
    rec_dtype: str = "float32",
    batch_size: int = 0,
) -> TuningKey:
    return TuningKey(
        device_kind=device_kind,
        case="decode",
        num_heads=num_heads,
        head_dim=head_dim,
        d_state=d_state,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        input_dtype=input_dtype,
        rec_dtype=rec_dtype,
        chunk_size=0,
        batch_size=batch_size,
    )


def _ssd3_prefill_key(
    *,
    device_kind: str = "TPU7x",
    num_heads: int,
    head_dim: int = 64,
    d_state: int = 128,
    chunk_size: int,
    mimo_rank: int = 1,
    is_mimo: bool = False,
    input_dtype: str = "bfloat16",
    rec_dtype: str = "float32",
    batch_size: int = 0,
) -> TuningKey:
    return TuningKey(
        device_kind=device_kind,
        case="prefill",
        num_heads=num_heads,
        head_dim=head_dim,
        d_state=d_state,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        input_dtype=input_dtype,
        rec_dtype=rec_dtype,
        chunk_size=chunk_size,
        batch_size=batch_size,
    )


# Empirically measured TPU7x configurations from `scripts/ssd3_fused_tuner.py`
# (BF16 activations, FP32 recurrent state and contractions). Entries with
# `batch_size=0` act as shape-level fallbacks for un-enumerated batch/token
# buckets; shapes not present here fall back to the VMEM-aware heuristics in
# `ssd3_fused_pallas.py`.
tuned_params_mapping: dict[TuningKey, TunableParams] = {
    # Mamba-3 SISO 1.5B TP=1 (H=64, P=64, N=128, R=1).
    _ssd3_decode_key(num_heads=64, batch_size=0): TunableParams(
        head_block=64, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_decode_key(num_heads=64, batch_size=1): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_decode_key(num_heads=64, batch_size=8): TunableParams(
        head_block=64, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_decode_key(num_heads=64, batch_size=16): TunableParams(
        head_block=64, vmem_limit_bytes=32 * MIB
    ),
    _ssd3_decode_key(num_heads=64, batch_size=32): TunableParams(
        head_block=64, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_decode_key(num_heads=64, batch_size=64): TunableParams(
        head_block=64, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_decode_key(num_heads=64, batch_size=128): TunableParams(
        head_block=64, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_prefill_key(num_heads=64, chunk_size=128, batch_size=0): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_prefill_key(num_heads=64, chunk_size=128, batch_size=2_048): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_prefill_key(num_heads=64, chunk_size=128, batch_size=8_192): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    # Mamba-3 MIMO 1.5B TP=1 (H=64, P=64, N=128, R=4).
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=0
    ): TunableParams(head_block=64, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=1
    ): TunableParams(head_block=64, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=8
    ): TunableParams(head_block=64, vmem_limit_bytes=32 * MIB),
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=16
    ): TunableParams(head_block=64, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=32
    ): TunableParams(head_block=64, vmem_limit_bytes=56 * MIB),
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=64
    ): TunableParams(head_block=64, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=64, mimo_rank=4, is_mimo=True, batch_size=128
    ): TunableParams(head_block=64, vmem_limit_bytes=48 * MIB),
    _ssd3_prefill_key(
        num_heads=64, chunk_size=32, mimo_rank=4, is_mimo=True, batch_size=0
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_prefill_key(
        num_heads=64, chunk_size=32, mimo_rank=4, is_mimo=True, batch_size=2_048
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_prefill_key(
        num_heads=64, chunk_size=32, mimo_rank=4, is_mimo=True, batch_size=8_192
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    # Mamba-3 SISO 1.5B TP=2 (H=32, P=64, N=128, R=1).
    _ssd3_decode_key(num_heads=32, batch_size=0): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_decode_key(num_heads=32, batch_size=1): TunableParams(
        head_block=32, vmem_limit_bytes=32 * MIB
    ),
    _ssd3_decode_key(num_heads=32, batch_size=16): TunableParams(
        head_block=32, vmem_limit_bytes=32 * MIB
    ),
    _ssd3_decode_key(num_heads=32, batch_size=64): TunableParams(
        head_block=32, vmem_limit_bytes=56 * MIB
    ),
    _ssd3_decode_key(num_heads=32, batch_size=128): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_prefill_key(num_heads=32, chunk_size=128, batch_size=0): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    _ssd3_prefill_key(num_heads=32, chunk_size=128, batch_size=2_048): TunableParams(
        head_block=16, vmem_limit_bytes=24 * MIB
    ),
    _ssd3_prefill_key(num_heads=32, chunk_size=128, batch_size=8_192): TunableParams(
        head_block=32, vmem_limit_bytes=48 * MIB
    ),
    # Mamba-3 MIMO 1.5B TP=2 (H=32, P=64, N=128, R=4).
    _ssd3_decode_key(
        num_heads=32, mimo_rank=4, is_mimo=True, batch_size=0
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=32, mimo_rank=4, is_mimo=True, batch_size=1
    ): TunableParams(head_block=32, vmem_limit_bytes=32 * MIB),
    _ssd3_decode_key(
        num_heads=32, mimo_rank=4, is_mimo=True, batch_size=16
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=32, mimo_rank=4, is_mimo=True, batch_size=64
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_decode_key(
        num_heads=32, mimo_rank=4, is_mimo=True, batch_size=128
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_prefill_key(
        num_heads=32, chunk_size=32, mimo_rank=4, is_mimo=True, batch_size=0
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_prefill_key(
        num_heads=32, chunk_size=32, mimo_rank=4, is_mimo=True, batch_size=2_048
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
    _ssd3_prefill_key(
        num_heads=32, chunk_size=32, mimo_rank=4, is_mimo=True, batch_size=8_192
    ): TunableParams(head_block=32, vmem_limit_bytes=48 * MIB),
}


def current_device_kind() -> str:
    """Return the JAX device kind used to compile the kernel."""
    devices = jax.local_devices()
    return devices[0].device_kind if devices else "unknown"


def make_decode_tuning_key(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    mimo_rank: int,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    batch_size: int = 0,
    is_mimo: bool | None = None,
    device_kind: str | None = None,
) -> TuningKey:
    """Build a decode lookup key from static kernel inputs."""
    resolved_is_mimo = mimo_rank > 1 if is_mimo is None else is_mimo
    return TuningKey(
        device_kind=device_kind or current_device_kind(),
        case="decode",
        num_heads=num_heads,
        head_dim=head_dim,
        d_state=d_state,
        mimo_rank=mimo_rank,
        is_mimo=resolved_is_mimo,
        input_dtype=jnp.dtype(input_dtype).name,
        rec_dtype=jnp.dtype(rec_dtype).name,
        chunk_size=0,
        batch_size=batch_size,
    )


def make_prefill_tuning_key(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int,
    is_mimo: bool,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    batch_size: int = 0,
    device_kind: str | None = None,
) -> TuningKey:
    """Build a prefill lookup key from static kernel inputs."""
    return TuningKey(
        device_kind=device_kind or current_device_kind(),
        case="prefill",
        num_heads=num_heads,
        head_dim=head_dim,
        d_state=d_state,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        input_dtype=jnp.dtype(input_dtype).name,
        rec_dtype=jnp.dtype(rec_dtype).name,
        chunk_size=chunk_size,
        batch_size=batch_size,
    )


def get_tuned_params(key: TuningKey) -> TunableParams | None:
    """Look up statically tuned parameters with shape-level fallback.

    Checks the exact key first (including ``batch_size``), then falls back to
    the batch-agnostic entry (``batch_size=0``) for the same device and kernel
    geometry. Returns ``None`` when no tuned entry matches.
    """
    params = tuned_params_mapping.get(key)
    if params is not None:
        return params
    if key.batch_size != 0:
        return tuned_params_mapping.get(replace(key, batch_size=0))
    return None
