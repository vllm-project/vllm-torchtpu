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
"""Owned tensors at compiled-program boundaries.

torch_tpu hands a compiled program the whole backing buffer of a view it is
given through an attribute source (vLLM's AOT forward lifts forward-context
and module attributes as graph inputs). A slice of a larger buffer then
reaches a program compiled for the slice's size as the larger buffer, and the
launch fails with ``RuntimeProgramInputMismatch ... expected s32[n] got
s32[N]``. An explicit argument that is a view costs an ``execute_as_strided``
program instead.

TODO: drop the owned copies here, in `vllm_torchtpu.utils.fresh_buffer`, and
in `vllm_torchtpu.megakernel.adapter.weight_source` (`_fresh_buffer` /
`_is_owned_buffer`) once the pinned torch_tpu has the fix for
https://github.com/google-pytorch/torch_tpu/issues/7425.

`static_shape_args_owned` strips dynamo's ``mark_dynamic`` stamp from the
arguments of a ``dynamic=False`` compiled region. vLLM's
``@support_torch_compile`` marks a model's ``input_ids``/``positions`` dynamic
on every forward by stamping the tensor object; the stamp outlives the
forward and outranks ``dynamic=False``, so the same object passed on to a
static region makes dynamo trace a SymInt, which torch_tpu rejects. The draft
regions in `spec_decode/eagle3.py` get their inputs straight from the draft
forward (e.g. ``positions`` into ``_draft_gather_rows``). Instead of an
``a[:]`` view (a view argument costs an ``execute_as_strided`` program), the
wrapper passes a ``detach()`` alias, which shares the whole storage (no
offset, no larger base), and returns a mutated argument as the caller's own
object.
"""

import functools
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.utils import fresh_buffer

# Attributes `torch._dynamo.mark_dynamic` (and its unbacked/hint variants)
# stamps onto the tensor object; any of them makes dynamo trace a dynamic dim.
_DYNAMO_STAMPS = (
    "_dynamo_dynamic_indices",
    "_dynamo_unbacked_indices",
    "_dynamo_strict_unbacked_indices",
    "_dynamo_weak_dynamic_indices",
    "_dynamo_hint_overrides",
    "_dynamo_dynamic_range",
    "_has_dynamo_dim_marking",
    # Set by AOTAutograd on the outputs of a graph with dynamic dims (no
    # `_has_dynamo_dim_marking`); dynamo traces it as a weak dynamic dim.
    "_dynamo_propagated_dynamic_indices",
)


def is_owned(t: torch.Tensor) -> bool:
    """True when `t` is exactly its storage: contiguous, offset 0, and the
    storage holds no more bytes than `t` (no larger base buffer behind it)."""
    if t._base is not None or t.storage_offset() != 0 or not t.is_contiguous():
        return False
    return t.untyped_storage().nbytes() == t.numel() * t.element_size()


def is_stamped(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and any(
        getattr(t, name, None) for name in _DYNAMO_STAMPS
    )


def static_shape_args_owned(fn: Callable) -> Callable:
    """Call `fn` with every stamped top-level tensor argument replaced by a
    stamp-free alias that owns its whole storage.

    An owned stamped argument becomes ``t.detach()`` (same storage, so an
    in-place write lands in the caller's tensor); a stamped view becomes an
    owned copy (`fresh_buffer`). A result that is one of the substituted
    aliases is returned as the caller's original tensor when the alias shared
    its storage, so the caller gets back exactly the object it passed, as
    without the wrapper.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        back: dict[int, torch.Tensor] = {}

        def strip(a):
            if not is_stamped(a):
                return a
            if is_owned(a):
                alias = a.detach()
                back[id(alias)] = a
                return alias
            # Not `clone()`: torch_tpu may satisfy a clone of a view by
            # aliasing the view's base buffer.
            return fresh_buffer(a)

        new_args = [strip(a) for a in args]
        new_kwargs = {k: strip(v) for k, v in kwargs.items()}
        out = fn(*new_args, **new_kwargs)
        if not back:
            return out
        if isinstance(out, torch.Tensor):
            return back.get(id(out), out)
        if isinstance(out, tuple):
            return tuple(
                back.get(id(o), o) if isinstance(o, torch.Tensor) else o for o in out
            )
        return out

    return wrapper
