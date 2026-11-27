# SPDX-License-Identifier: Apache-2.0
"""q38 L3 D62(b) MFC-AR: the fused MoE decode kernel's TP all-reduce handed to an outside all-reduce at large token
buckets (pure JAX; the torch wiring is ``layers/adapter/fused_moe_decode.py``).

Form copy (q38 MOED-3, on the living line): L3-MFCAR's module (f2839b8b6 + ae3a935d8, md5 b63978cc) with one addition,
the reducer choice ``VLLM_TPU_MOE_DECODE_AR_REDUCE`` (MOEDX's MFC family: arm h = H8, arm x = the stock XLA psum of the
bf16 partial). Unset or "h8" is L3-MFCAR's behaviour exactly.

Why (labels as in reports/lane_decode_L3_rowrep.md section 6): the kernel ends with a flat exchange, one remote copy
per peer of its partial column chunk, an f32 sum, then a flat all-gather (C, fused_moe_decode_kernel.py
``all_to_all_sum`` + gather). It costs 8.5 / 15.0 us at 16 / 64 rows (M, ARB1 T84e MSC), against the standalone H8
hierarchical all-reduce (``tp8_hier_all_reduce``: die-to-die pair sum, a 4-chip exchange on half the bytes, an
all-gather) at 9.7 / 11.8 / 15.1 / about 22.5 us at 16 / 64 / 96 / 224 rows (M, RA1 + ARB1). Above 64 rows the flat
exchange's cost is extrapolated (I), which the MOEDX microbench (q38-moedx-1) and the STEP car re-measure.

What this does: with ``VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS=N`` (a multiple of 16 in [16, 256]) a fused MoE decode
call whose token bucket has at least N rows runs the kernel with ``partial_sum=True`` (no collective in the call) and
then reduces its [rows, hidden] bf16 partial in the same program:
  reducer "h8" (default): H8 (needs the shape H8 takes: a multiple of 16, at most ``VLLM_TPU_DECODE_TP_AR_MAX_ROWS``,
    up to 384 with HC2-B P-AR384), with the wire of ``VLLM_TPU_DECODE_TP_AR``'s mode (h8: bf16, h8x: f32);
  reducer "xla": ``lax.psum`` of the bf16 partial over the EP axis (the in-engine all-reduce; any row count).
Smaller buckets keep the kernel's own reduction. The bucket is static inside the op, so the choice costs nothing at
run time.

Default off: unset or empty returns 0 here, the adapter's op key and closure are unchanged and every program is
the stock one; the compile key is unchanged (``compile_factors`` is empty and the compiler adds it only when set).
Fail-closed: any other value raises, and reducer "h8" without ``VLLM_TPU_DECODE_TP_AR`` raises at arming (the MoE
partial is reduced by that op's H8 in that op's wire; there is no default wire to fall back to silently).

Numerics (NB, not bitwise): the kernel's own reduction is bf16 of the f32 sum, in rank order, of the 8 bf16 partials
(C). H8 sums the same bf16 partials in its declared order (``tp8_hier_all_reduce.reference``): pair sums, then chips
in order; with the f32 wire that is one rounding of an f32 sum in another order, with the bf16 wire the pair sums are
rounded to bf16 first. The XLA psum's order and intermediate precision are XLA's. So above N the output differs from
the stock output in the last bits (MoE RMS 8.3e-4 vs 5.7e-4 in the 11-14 CPU check): accuracy gate before dash use.
"""

from __future__ import annotations

import os

ENV = "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS"
REDUCE_ENV = "VLLM_TPU_MOE_DECODE_AR_REDUCE"
REDUCERS = ("h8", "xla")


def min_rows() -> int:
    """0 (off: unset or empty) or N, a multiple of 16 in [16, H8's MAX_ROWS]. Anything else raises: a typo must not
    silently serve stock."""
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return 0
    from vllm_torchtpu.kernels.collectives import tp8_hier_all_reduce as h8

    if not raw.isdigit():
        raise ValueError(f"{ENV}={raw!r}: expected '' (off) or a multiple of 16 in [16, {h8.MAX_ROWS}]")
    value = int(raw)
    if not (16 <= value <= h8.MAX_ROWS) or value % 16:
        raise ValueError(f"{ENV}={raw!r}: expected '' (off) or a multiple of 16 in [16, {h8.MAX_ROWS}]")
    return value


def reducer() -> str:
    """'h8' (unset, empty or 'h8') or 'xla'. Anything else raises."""
    raw = os.environ.get(REDUCE_ENV, "").strip()
    if raw in ("", "h8"):
        return "h8"
    if raw == "xla":
        return "xla"
    raise ValueError(f"{REDUCE_ENV}={raw!r}: expected '' / 'h8' (H8) or 'xla' (XLA psum)")


def compile_factors() -> dict[str, str]:
    """The compile-key factors: empty when off, so every key is unchanged; the reducer joins only when set."""
    n = min_rows()
    if not n:
        return {}
    factors = {ENV: str(n)}
    raw = os.environ.get(REDUCE_ENV, "").strip()
    if raw:
        reducer()  # fail-closed on a typo
        factors[REDUCE_ENV] = raw
    return factors


def config(device_ids) -> tuple | None:
    """None when off. When on: (N, wire, pairs, max_rows), static, part of the MoE op's closure key. Reducer "h8":
    wire is H8's ("bf16" / "f32"), ``device_ids`` are the EP mesh's TPU device ids in mesh order (H8's pairs; a wrong
    guess costs speed only, never the sum); raises when ``VLLM_TPU_DECODE_TP_AR`` is not set. Reducer "xla":
    (N, "xla", (), 0); device_ids are not used."""
    n = min_rows()
    if not n:
        return None
    if reducer() == "xla":
        return (n, "xla", (), 0)
    from vllm_torchtpu.kernels.collectives import tp8_ar_decode_fn as ar

    mode = ar.mode()
    if not mode:
        raise RuntimeError(
            f"{ENV}={n} needs {ar.ENV} set (one of {', '.join(sorted(ar.MODES))}) or {REDUCE_ENV}=xla: the MoE partial "
            "is reduced by the H8 decode all-reduce in that mode's wire"
        )
    pairs = ar.pairs_from_device_ids(tuple(int(d) for d in device_ids))
    return (n, ar.MODES[mode], pairs, ar.max_rows())


def engaged(rows: int, hidden: int, dtype, cfg) -> bool:
    """True when a [rows, hidden] call takes the partial + outside all-reduce path: on, rows >= N, and (H8) H8 takes
    the shape."""
    if cfg is None:
        return False
    n, wire, _pairs, cap = cfg
    if rows < n:
        return False
    if wire == "xla":
        return True
    from vllm_torchtpu.kernels.collectives import tp8_hier_all_reduce as h8

    return h8.supports(rows, hidden, dtype, cap)


def reduce_partial(partial, *, axis: str, cfg, interpret=False):
    """One member's all-reduce of its [rows, hidden] bf16 MoE partial (inside shard_map): H8 through the decode
    all-reduce op's own per-member body (tp8_ar_decode_fn.local_body) in cfg's wire, or the XLA psum. Callers check
    ``engaged``."""
    _n, wire, pairs, cap = cfg
    if wire == "xla":
        from jax import lax

        return lax.psum(partial, axis)
    from vllm_torchtpu.kernels.collectives import tp8_ar_decode_fn as ar

    return ar.local_body(partial, axis=axis, pairs=pairs, wire=wire, max_rows_=cap, interpret=interpret)
