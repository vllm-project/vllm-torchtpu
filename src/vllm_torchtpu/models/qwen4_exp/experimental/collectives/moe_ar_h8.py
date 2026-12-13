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
"""MFC-AR: the fused MoE decode kernel's TP all-reduce handed to an outside
all-reduce at large token buckets (pure JAX; the torch wiring is in
``moe_decode.py``).

With ``VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS=N`` (a multiple of 16 in [16, 256],
or any integer in [1, ``VLLM_TPU_DECODE_TP_AR_MAX_ROWS``] when
``VLLM_TPU_DECODE_TP_AR_PAD16=1``) a fused MoE decode call whose token bucket
has at least N rows runs the kernel with ``partial_sum=True`` (no collective in
the call) and then reduces its [rows, hidden] bf16 partial in the same program:
  reducer "h8" (default): H8 (a multiple of 16, or 1..cap zero-padded to the
    next multiple of 16 and sliced back when ``VLLM_TPU_DECODE_TP_AR_PAD16=1``,
    at most ``VLLM_TPU_DECODE_TP_AR_MAX_ROWS``, up to 384), with the wire of
    ``VLLM_TPU_DECODE_TP_AR``'s mode (h8: bf16, h8x: f32);
  reducer "xla": ``lax.psum`` of the bf16 partial over the EP axis (any row
    count).
Smaller buckets keep the kernel's own reduction. The bucket is static inside
the op, so the choice costs nothing at run time.

Default off: unset, empty, or 0 returns 0 here, the adapter's op key and
closure are unchanged and every program is the stock one; the compile key is
unchanged (``compile_factors`` is empty and the compiler adds it only when set).
Fail-closed: any other value raises, and reducer "h8" without
``VLLM_TPU_DECODE_TP_AR`` raises at arming (the MoE partial is reduced by that
op's H8 in that op's wire; there is no default wire to fall back to silently).
"""

from __future__ import annotations

from .. import envs

ENV = "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS"
REDUCE_ENV = "VLLM_TPU_MOE_DECODE_AR_REDUCE"
REDUCERS = ("h8", "xla")


def min_rows() -> int:
    """0 (off: unset, empty, or 0) or N: a multiple of 16 in [16, H8's MAX_ROWS]
    by default, or any int in [1, ar.max_rows()] when VLLM_TPU_DECODE_TP_AR_PAD16=1.
    Anything else raises: a typo must not silently serve stock."""
    value = envs.VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS
    if not value:
        return 0
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_ar_decode_fn as ar,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_hier_all_reduce as h8,
    )

    pad16 = ar.pad16()
    if pad16:
        cap = ar.max_rows()
        if not (1 <= value <= cap):
            raise ValueError(
                f"{ENV}={value!r} (with {ar.PAD16_ENV}=1): expected 0 / '' (off) "
                f"or an integer in [1, {cap}]"
            )
        return value
    if not (16 <= value <= h8.MAX_ROWS) or value % 16:
        raise ValueError(
            f"{ENV}={value!r}: expected 0 / '' (off) or a multiple of 16 "
            f"in [16, {h8.MAX_ROWS}] (set {ar.PAD16_ENV}=1 for 1..{h8.MAX_ROWS})"
        )
    return value


def reducer() -> str:
    """'h8' (unset, empty or 'h8') or 'xla'. Anything else raises."""
    raw = str(envs.VLLM_TPU_MOE_DECODE_AR_REDUCE or "").strip()
    if raw in ("", "h8"):
        return "h8"
    if raw == "xla":
        return "xla"
    raise ValueError(
        f"{REDUCE_ENV}={raw!r}: expected '' / 'h8' (H8) or 'xla' (XLA psum)"
    )


def compile_factors() -> dict[str, str]:
    """The compile-key factors: empty when off, so every key is unchanged;
    the reducer and PAD16 join only when set."""
    n = min_rows()
    if not n:
        return {}
    factors = {ENV: str(n)}
    raw = str(envs.VLLM_TPU_MOE_DECODE_AR_REDUCE or "").strip()
    if raw:
        reducer()  # fail-closed on a typo
        factors[REDUCE_ENV] = raw
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_ar_decode_fn as ar,
    )

    if reducer() == "h8" and ar.pad16():
        factors[ar.PAD16_ENV] = "1"
    return factors


def config(device_ids) -> tuple | None:
    """None when off. When on: (N, wire, pairs, max_rows[, pad16]), static,
    part of the MoE op's closure key. Reducer "h8": wire is H8's ("bf16" /
    "f32"), ``device_ids`` are the EP mesh's TPU device ids in mesh order
    (H8's pairs); raises when ``VLLM_TPU_DECODE_TP_AR`` is not set. Reducer
    "xla": (N, "xla", (), 0); device_ids are not used."""
    n = min_rows()
    if not n:
        return None
    if reducer() == "xla":
        return (n, "xla", (), 0)
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_ar_decode_fn as ar,
    )

    mode = ar.mode()
    if not mode:
        raise RuntimeError(
            f"{ENV}={n} needs {ar.ENV} set (one of {', '.join(sorted(ar.MODES))}) "
            f"or {REDUCE_ENV}=xla: the MoE partial is reduced by the H8 decode "
            "all-reduce in that mode's wire"
        )
    pairs = ar.pairs_from_device_ids(tuple(int(d) for d in device_ids))
    cap = ar.max_rows()
    if ar.pad16():
        return (n, ar.MODES[mode], pairs, cap, True)
    return (n, ar.MODES[mode], pairs, cap)


def engaged(rows: int, hidden: int, dtype, cfg) -> bool:
    """True when a [rows, hidden] call takes the partial + outside all-reduce
    path: on, rows >= N, and (H8) H8 takes the shape (directly or via PAD16)."""
    if cfg is None:
        return False
    n, wire, _pairs, cap, *rest = cfg
    pad16 = bool(rest[0]) if rest else False
    if rows < n:
        return False
    if wire == "xla":
        return True
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_ar_decode_fn as ar,
    )

    return ar.padded_rows(rows, hidden, dtype, cap, pad16) != 0


def reduce_partial(partial, *, axis: str, cfg, interpret=False):
    """One member's all-reduce of its [rows, hidden] bf16 MoE partial (inside
    shard_map): H8 through the decode all-reduce op's own per-member body
    (tp8_ar_decode_fn.local_body) in cfg's wire, or the XLA psum. Callers check
    ``engaged``."""
    _n, wire, pairs, cap, *rest = cfg
    pad16 = bool(rest[0]) if rest else False
    if wire == "xla":
        from jax import lax

        return lax.psum(partial, axis)
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_ar_decode_fn as ar,
    )

    return ar.local_body(
        partial,
        axis=axis,
        pairs=pairs,
        wire=wire,
        max_rows_=cap,
        interpret=interpret,
        pad16_=pad16,
    )
