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
"""Torch bridge for the dense-row top-p recovery kernel
(``kernels/top_p_sample.py``, TPU_SAMPLER_TOP_P_KERNEL)."""

import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels import top_p_sample as kernel


def _fake(logits, recover_u, params, draft):
    return torch.empty((kernel.ROWS, 128), dtype=torch.int32, device=logits.device)


def _fake_shards(logits, recover_u, params, draft):
    rows = -(-logits.shape[1] // kernel.ROWS) * kernel.ROWS
    return torch.empty((rows, 128), dtype=torch.int32, device=logits.device)


_op = None
# (skip_pad, row_width, vocab) -> op: the static kernel options are part of
# the op, one registration each.
_variant_ops: dict[tuple, object] = {}


def _get_op():
    """The registered op; built at first use outside a forward (`arm`)."""
    global _op
    if _op is None:
        from torch_tpu._internal import pallas

        _op = pallas.jax_op("pallas::top_p_rows", kernel.top_p_rows)
        _op.register_fake(_fake)
    return _op


def _get_skip_pad_op():
    """`top_p_rows` with ``skip_pad`` (TPU_SAMPLER_TOP_P_SKIP_PAD)."""
    key = ("skip_pad",)
    op = _variant_ops.get(key)
    if op is None:
        import functools

        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            "pallas::top_p_rows_skip_pad",
            functools.partial(kernel.top_p_rows, skip_pad=True),
        )
        op.register_fake(_fake)
        _variant_ops[key] = op
    return op


def _get_verify_op():
    """`top_p_rows` returning the verify words
    (TPU_SPEC_VERIFY_ROW_SPLIT_HEAD_TOPP_KERNEL)."""
    key = ("verify",)
    op = _variant_ops.get(key)
    if op is None:
        import functools

        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            "pallas::top_p_rows_verify",
            functools.partial(kernel.top_p_rows, verify=True),
        )
        op.register_fake(_fake)
        _variant_ops[key] = op
    return op


def arm_verify() -> None:
    """Register `verify_rows`' op eagerly, before any sampler graph traces."""
    _get_verify_op()


def _get_shards_op(row_width: int, vocab: int):
    """`top_p_rows_shards` for one head geometry (TPU_SAMPLER_SHARD_LAYOUT)."""
    key = ("shards", row_width, vocab)
    op = _variant_ops.get(key)
    if op is None:
        import functools

        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            f"pallas::top_p_rows_shards_{row_width}_{vocab}",
            functools.partial(
                kernel.top_p_rows_shards, row_width=row_width, vocab=vocab
            ),
        )
        op.register_fake(_fake_shards)
        _variant_ops[key] = op
    return op


def arm(shard_geometry: tuple[int, int] | None = None) -> bool:
    """Register the ops eagerly (Dynamo cannot trace a registration inside a
    forward). ``shard_geometry``: the head's (shard width, vocab) for
    TPU_SAMPLER_SHARD_LAYOUT. Returns whether the kernel path is on."""
    if not envs.TPU_SAMPLER_TOP_P_KERNEL:
        return False
    _get_op()
    if envs.TPU_SAMPLER_TOP_P_SKIP_PAD:
        _get_skip_pad_op()
    if envs.TPU_SAMPLER_SHARD_LAYOUT and shard_geometry is not None:
        _get_shards_op(*shard_geometry)
    return True


def shards_armed(row_width: int, vocab: int) -> bool:
    """Whether the shard-layout kernel serves a head of this geometry."""
    return (
        envs.TPU_SAMPLER_TOP_P_KERNEL
        and envs.TPU_SAMPLER_SHARD_LAYOUT
        and ("shards", row_width, vocab) in _variant_ops
    )


def applies(logits: torch.Tensor) -> bool:
    """Whether recovering ``logits [rows, vocab]`` can run on the kernel."""
    return (
        envs.TPU_SAMPLER_TOP_P_KERNEL
        and _op is not None
        and logits.device.type == "tpu"
        and logits.dim() == 2
        and logits.shape[-1] % 128 == 0
    )


def recover(
    logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor | None,
    recover_u: torch.Tensor,
    top_p_marks: torch.Tensor | None = None,
) -> torch.Tensor:
    """int32 ``[rows]``: `rejection_sampler._recover_tokens` without top-k
    or draft probabilities (``top_p`` None: no top-p), 8 rows per call.
    ``recover_u``: f32 ``[rows, vocab]`` uniforms or int32 ``[rows]`` stream
    keys (TPU_SAMPLER_KEYED_RNG; the kernel hashes them with the vocab ids).

    TPU_SAMPLER_TOP_P_SKIP_PAD: rows whose top_p is `kernel.PAD_TOP_P` (the
    runner's padding requests) are skipped. Without top-p (``top_p`` None)
    the given top_p still marks them: every real row's is 1.0 then, and the
    kernel takes any top_p >= 1 as no top-p."""
    skip_pad = envs.TPU_SAMPLER_TOP_P_SKIP_PAD
    op = _get_skip_pad_op() if skip_pad else _get_op()
    rows, vocab = logits.shape
    shape = (rows, vocab // 128, 128)
    logits = logits.view(shape)
    if recover_u.dim() == 2:
        recover_u = recover_u.view(shape)
    temperatures = temperatures.float().view(rows)
    if top_p is None and not (skip_pad and top_p_marks is not None):
        top_p = torch.ones_like(temperatures)
    elif top_p is None:
        top_p = top_p_marks.float().view(rows)
    else:
        top_p = top_p.float().view(rows)
    draft = draft_token_ids.to(torch.int32).view(rows)
    tokens = []
    for lo in range(0, rows, kernel.ROWS):
        hi = min(lo + kernel.ROWS, rows)
        params = torch.stack([temperatures[lo:hi], top_p[lo:hi]])
        out = op(logits[lo:hi], recover_u[lo:hi], params, draft[lo:hi])
        tokens.append(out[: hi - lo, 0])
    return tokens[0] if len(tokens) == 1 else torch.cat(tokens)


def recover_shards(
    logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor | None,
    recover_u: torch.Tensor,
    row_width: int,
    vocab: int,
) -> torch.Tensor:
    """`recover` on gathered vocab shards ``[tp, rows, padded shard]``
    (TPU_SAMPLER_SHARD_LAYOUT), one call for every row. ``recover_u``: int32
    ``[rows]`` stream keys, or f32 uniforms laid out like ``logits``."""
    op = _get_shards_op(row_width, vocab)
    rows = logits.shape[1]
    temperatures = temperatures.float().view(rows)
    top_p = torch.ones_like(temperatures) if top_p is None else top_p.float().view(rows)
    params = torch.stack([temperatures, top_p])
    draft = draft_token_ids.to(torch.int32).view(rows)
    return op(logits, recover_u, params, draft)[:rows, 0]


def verify_rows(
    logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor | None,
    keys: torch.Tensor,
) -> torch.Tensor:
    """int32 ``[rows, 3]``: per row of ``logits [rows, vocab]`` (vocab a
    multiple of 128) the verify words of `rejection_sampler._verify_rows_block`
    (target argmax, recovered token, the bits of the draft's top-p
    probability) without top-k (``top_p`` None: no top-p), 8 rows per call.
    ``keys``: int32 ``[rows]`` stream keys. The sums run in another order
    than XLA's: same ids up to float32 rounding at a boundary."""
    op = _get_verify_op()
    rows, vocab = logits.shape
    logits = logits.view(rows, vocab // 128, 128)
    temperatures = temperatures.float().view(rows)
    top_p = torch.ones_like(temperatures) if top_p is None else top_p.float().view(rows)
    draft = draft_token_ids.to(torch.int32).view(rows)
    words = []
    for lo in range(0, rows, kernel.ROWS):
        hi = min(lo + kernel.ROWS, rows)
        params = torch.stack([temperatures[lo:hi], top_p[lo:hi]])
        out = op(logits[lo:hi], keys[lo:hi], params, draft[lo:hi])
        words.append(out[: hi - lo, :3])
    return words[0] if len(words) == 1 else torch.cat(words)
