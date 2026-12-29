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
"""Give every persistent MiniMax-M3 tensor a buffer of its own shape (always
on; MiniMaxM3Hooks.on_load).

torch_tpu hands a compiled program the device buffer behind each argument. A
parameter or buffer that is a view, or whose storage is a buffer of another
shape, is re-materialized by a standalone eager ``tt_jit_execute_as_strided``
program before every forward (see ``vllm_torchtpu.utils.fresh_buffer``). On
the structure branch the c4 xprof shows ~59 such programs per target forward
(54 x 4 small uint8 arguments plus 5 more), ~24 ms of device time per decode
step, none in the reference.

After load, `canonicalize` walks a model's parameters and buffers, replaces
each non-canonical one with ``fresh_buffer`` (once, at load time) and logs
what it replaced. Tensors that share storage with another registered tensor
are aliases on purpose (tied or in-place state) and are only logged, as are
dtypes ``fresh_buffer`` cannot copy (packed 4-bit).
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import torch
from torch import nn

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer

logger = init_logger(__name__)

# Packed sub-byte dtypes: `fresh_buffer`'s `+ 0` / bf16 round trip is not
# defined for them (see its docstring); reported, never copied.
_UNCOPYABLE = frozenset(
    d
    for d in (
        getattr(torch, "float4_e2m1fn_x2", None),
        getattr(torch, "uint4", None),
        getattr(torch, "int4", None),
    )
    if d is not None
)


@dataclass(frozen=True)
class Finding:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    reason: str
    action: str  # "replaced", "aliased", "uncopyable"


def _storage_key(t: torch.Tensor) -> tuple[int, int] | None:
    """(data_ptr, nbytes) of `t`'s storage, or None for a tensor type whose
    storage cannot be read (logged once per type and error: its storage-size
    and alias checks are skipped)."""
    try:
        st = t.untyped_storage()
        return (int(st.data_ptr()), int(st.nbytes()))
    except Exception as e:
        logger.warning_once(
            "[canonical-buffers] cannot read the storage of a %s (%s: %s): its "
            "storage-size and alias checks are skipped",
            type(t).__name__,
            type(e).__name__,
            e,
        )
        return None


def non_canonical_reason(t: torch.Tensor) -> str | None:
    """Why `t` is not a plain tensor that owns a buffer of its own shape, or
    None if it is."""
    if t._base is not None:
        return "view"
    if t.storage_offset() != 0:
        return f"storage_offset={t.storage_offset()}"
    if not t.is_contiguous():
        return f"strides={tuple(t.stride())}"
    key = _storage_key(t)
    if key is not None and t.numel() and key[1] != t.numel() * t.element_size():
        return f"storage_bytes={key[1]}!={t.numel() * t.element_size()}"
    return None


def _named_tensors(model: nn.Module):
    """(module, attr, kind, qualified name, tensor) for every parameter and
    buffer, each module-attribute slot once."""
    for mod_name, mod in model.named_modules(remove_duplicate=False):
        for attr, p in list(mod._parameters.items()):
            if p is not None:
                yield mod, attr, "param", f"{mod_name}.{attr}".lstrip("."), p
        for attr, b in list(mod._buffers.items()):
            if b is not None:
                yield mod, attr, "buffer", f"{mod_name}.{attr}".lstrip("."), b


def canonicalize(model: nn.Module, label: str = "model") -> list[Finding]:
    """Replace every non-canonical parameter/buffer of `model` by a fresh
    buffer of its own shape (see module docstring). Returns the findings."""
    entries = list(_named_tensors(model))
    # Storage users across distinct tensor objects: >1 means a deliberate
    # alias between registered tensors.
    users: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
    for _, _, _, _, t in entries:
        key = _storage_key(t)
        if key is not None:
            users[key].add(id(t))

    findings: list[Finding] = []
    replaced: dict[int, torch.Tensor] = {}  # id(old data) -> new tensor
    for mod, attr, kind, name, t in entries:
        data = t.data if isinstance(t, nn.Parameter) else t
        prior = replaced.get(id(t))
        if prior is not None:  # same object registered under another name
            if kind == "buffer":
                mod._buffers[attr] = prior
            continue
        reason = non_canonical_reason(data)
        if reason is None:
            continue
        key = _storage_key(data)
        shape, dtype = tuple(data.shape), data.dtype
        if key is not None and len(users[key]) > 1:
            findings.append(Finding(name, shape, dtype, reason, "aliased"))
            continue
        if dtype in _UNCOPYABLE:
            findings.append(Finding(name, shape, dtype, reason, "uncopyable"))
            continue
        fresh = fresh_buffer(data)
        if kind == "param":
            t.data = fresh
            replaced[id(t)] = t
        else:
            mod._buffers[attr] = fresh
            replaced[id(t)] = fresh
        findings.append(Finding(name, shape, dtype, reason, "replaced"))
    _log(label, findings)
    return findings


def _log(label: str, findings: list[Finding]) -> None:
    by_action = collections.Counter(f.action for f in findings)
    logger.info(
        "[canonical-buffers] %s: %d non-canonical persistent tensors (%s)",
        label,
        len(findings),
        ", ".join(f"{k} {v}" for k, v in sorted(by_action.items())) or "none",
    )
    groups: dict[tuple, list[str]] = collections.defaultdict(list)
    for f in findings:
        groups[(f.action, f.shape, str(f.dtype), f.reason)].append(f.name)
    for (action, shape, dtype, reason), names in sorted(
        groups.items(), key=lambda kv: -len(kv[1])
    ):
        logger.info(
            "[canonical-buffers] %s %s x%d %s %s (%s), e.g. %s",
            label,
            action,
            len(names),
            list(shape),
            dtype,
            reason,
            names[0],
        )
