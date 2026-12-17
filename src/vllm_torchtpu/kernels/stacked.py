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
"""Stacked-layer operands for Pallas kernels.

A per-layer tensor (weights, KV cache) can live as one ``[L, ...]`` stack.
Slicing the stack in XLA (``stack[l]``) before a Pallas call copies the whole
stack into that call, so a Pallas consumer instead takes the stack plus a layer
index and reads ``ref.at[layer]`` in place.

`layer_kernel` adapts an unmodified kernel body: the layer index is one more
int32 scalar-prefetch operand, the LAST one (after the kernel's own scalar
prefetch, so the body's scalar order is unchanged), and the inputs (and
aliased outputs) at the given positions are rebound to ``ref.at[layer]``
before the body runs. One compiled kernel serves every layer, and the index
may be traced (a fori_loop index).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import jax
import jax.numpy as jnp


def at_layer(ref, layer):
    """``ref.at[layer]`` for a stacked ref; recurses into dataclass pytrees of
    refs (e.g. gmm_v2.WeightsRef); None stays None."""
    if ref is None:
        return None
    if not hasattr(ref, "at") and dataclasses.is_dataclass(ref) and not isinstance(ref, type):
        return dataclasses.replace(
            ref,
            **{f.name: at_layer(getattr(ref, f.name), layer) for f in dataclasses.fields(ref)},
        )
    return ref.at[layer]


def layer_kernel(kernel, num_prefetch: int, stacked: Iterable[int], share: dict | None = None):
    """Wraps `kernel` for stacked operands.

    The wrapped kernel takes ``num_prefetch`` scalar-prefetch refs, then the
    int32[1] layer ref, then the kernel's other refs. ``stacked`` indexes the
    refs after the scalar prefetch (inputs, then outputs, then scratch) that
    carry a leading ``[L]`` dim; the body sees them as ``ref.at[layer]``. An entry
    ``(i, div)`` reads row ``layer // div``; equivalently ``share`` ({position: n}):
    stacks whose row is shared by ``n`` consecutive layers (the 4-bit scale pages,
    `msa_fp4.layers_per_scale_page`) are read at ``layer // n``. The wrapper keeps
    the kernel's ``keywords`` (a functools.partial's statics) for callers that
    inspect them.
    """
    share = dict(share or {})
    pairs = []
    for i in stacked:
        i, div = (i, 1) if isinstance(i, int) else tuple(i)
        pairs.append((i, share.get(i, div)))
    stacked = tuple(pairs)

    def wrapped(*refs, **kw):
        pre = refs[:num_prefetch]
        layer = refs[num_prefetch][0]
        rest = list(refs[num_prefetch + 1:])
        for i, div in stacked:
            rest[i] = at_layer(rest[i], layer if div == 1 else layer // div)
        return kernel(*pre, *rest, **kw)

    if hasattr(kernel, "keywords"):
        wrapped.keywords = kernel.keywords
    return wrapped


def layer_view(x):
    """Per-layer abstract value of a stacked ``[L, ...]`` array (shapes and
    dtypes for configs and checks); None stays None."""
    return None if x is None else jax.ShapeDtypeStruct(x.shape[1:], x.dtype)


def layer_index(layer) -> jax.Array:
    """The layer index as the int32[1] scalar-prefetch operand."""
    return jnp.asarray(layer, jnp.int32).reshape((1,))


def check_scale_dtype(*scales) -> None:
    """Stacked expert scales: float32, or bf16 pairs (int32 words, kernels/megablox/scale_pairs) unpacked by the
    kernels; all non-None scales in the same format. Raises on any other dtype (an astype would copy the stack)."""
    present = [s for s in scales if s is not None]
    if not present:
        return
    if all(s.dtype == jnp.float32 for s in present) or all(s.dtype == jnp.int32 for s in present):
        return
    raise ValueError(
        "stacked scales must all be float32 or all bf16 pairs (int32): "
        f"got {[str(s.dtype) for s in present]}"
    )


def check_dtype(dtype, *arrays) -> None:
    """In stacked mode an astype would copy the whole stack, so the stack must
    already have the kernel's dtype (cast once at load)."""
    for a in arrays:
        if a is not None and a.dtype != dtype:
            raise ValueError(f"stacked operand must be {jnp.dtype(dtype)}, got {a.dtype}")


def window(x, layer, div: int = 1):
    """Row ``layer // div`` of a stacked ``[L, ...]`` array as a ``[1, ...]``
    window (a dynamic slice: XLA may copy it). None stays None."""
    if x is None:
        return None
    row = jnp.asarray(layer, jnp.int32).reshape(()) // div
    return jax.lax.dynamic_slice_in_dim(x, row, 1, axis=0)


def put_window(x, w, layer, div: int = 1):
    """The inverse of `window`: ``w [1, ...]`` written back at row ``layer //
    div`` of ``x`` (a dynamic update slice, in place on a donated / carried
    stack). None stays None."""
    if x is None:
        return None
    row = jnp.asarray(layer, jnp.int32).reshape(()) // div
    return jax.lax.dynamic_update_slice_in_dim(x, w, row, axis=0)
