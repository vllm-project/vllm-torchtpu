# SPDX-License-Identifier: Apache-2.0
"""Torch custom-op boundaries for Qwen TPU kernels."""

import functools
import hashlib
import logging

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.gated_residual import gated_residual_fn
from vllm_torchtpu.kernels.qwen4_exp.hc_decode import hc_decode_mix
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_cmp import hc_decode_mix_auto
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_wide import logger as _hck_logger
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_wide import rank_fields as _hck_rank_fields
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_wide import (
    MODES as WIDE_MODES,
    hc_decode_mix_wide_auto,
)
from vllm_torchtpu.kernels.qwen4_exp.hc_full import _full_mix
from vllm_torchtpu.kernels.qwen4_exp.hc_norm import _normalize
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_fused import hc_prefill_mix
from vllm_torchtpu.kernels.qwen4_exp.hc_up import _up_epilogue

logger = logging.getLogger(__name__)


@functools.cache
def build_gated_residual_op(
    branches: int, hidden: int, token_tile: int, partial: bool = False
):
    op = pallas.jax_op(
        f"qwen4_exp::gated_residual_b{branches}_h{hidden}_m{token_tile}"
        f"{'_p' if partial else ''}_v1",
        gated_residual_fn(branches, hidden, token_tile, partial),
    )

    @op.register_fake
    def fake(residual, block, gates):
        return residual.new_empty(residual.shape)

    return op


@functools.cache
def build_full_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    token_tile: int,
    partial: bool = False,
    norm_impl: str = "vpu",
):
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    def core(
        x: jax.Array, weight: jax.Array, down: jax.Array, up: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _full_mix(
            x,
            weight,
            down,
            up,
            branches=branches,
            hidden=hidden,
            eps=eps,
            token_tile=token_tile,
            partial=partial,
            norm_impl=norm_impl,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_full_c{branches}_h{hidden}_m{token_tile}_e{eps_tag}"
        f"{'_p' if partial else ''}{'' if norm_impl == 'vpu' else '_n' + norm_impl}_v1",
        core,
    )

    @op.register_fake
    def fake(x, weight, down, up):
        return (
            x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16),
            x.new_empty(x.shape, dtype=torch.bfloat16),
        )

    return op


@functools.cache
def build_norm_op(branches: int, hidden: int, eps: float, token_tile: int):
    """Register a local Pallas op for complete prefill token tiles."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    def core(input_tensor: jax.Array, weight: jax.Array) -> jax.Array:
        return _normalize(
            input_tensor,
            weight,
            branches=branches,
            hidden=hidden,
            eps=eps,
            token_tile=token_tile,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_norm_c{branches}_h{hidden}_m{token_tile}_e{eps_tag}_v2",
        core,
    )

    @op.register_fake
    def fake(input_tensor, weight):
        return input_tensor.new_empty(input_tensor.shape)

    return op


@functools.cache
def build_up_epilogue_op(branches: int, hidden: int, token_tile: int):
    """Register a local JAX op; callers gate it to whole prefill tiles."""

    def core(mid: jax.Array, norm: jax.Array, weight: jax.Array) -> jax.Array:
        return _up_epilogue(
            mid, norm, weight, branches=branches, hidden=hidden, token_tile=token_tile
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_up_epilogue_c{branches}_h{hidden}_m{token_tile}_v1", core
    )

    @op.register_fake
    def fake(mid, norm, weight):
        return mid.new_empty((mid.shape[0], hidden), dtype=torch.bfloat16)

    return op


@functools.cache
def _log_w1_sched(tag: str) -> None:
    """q38 HCK runtime engagement line (once per tag per process = per TP rank, at decode HC op build: model
    construction, so it prints on a warm compile cache too). q38 HCK-2: plain info through the vLLM logger with the
    rank identity appended (per-rank engagement rule)."""
    msg = (
        "q38 HCK: TPU_QWEN4_HC_DECODE_W1_SCHED=1 engaged: hc_decode_wide mode 1 "
        f"schedule v2 (all copies at entry, one-pass B2), op tag {tag},"
    )
    _hck_logger.info(msg + _hck_rank_fields())


def _decode_mix_choice():
    """The fused decode HC mix and its op-name tag.

    TPU_QWEN4_HC_DECODE_WIDE (q38 HC-HIGHROWS, 0 = off) 1 / 2 runs
    hc_decode_wide.py's served-order / cmp-math mode at 160-511 rows (a
    multiple of 16); TPU_QWEN4_HC_DECODE_COMPARE runs hc_decode_cmp.py at
    16-256 rows. They are exclusive. TPU_QWEN4_HC_DECODE_COMPARE_SIGMOID
    (q38 HC-HIGHROWS-2 CMP-S, only with COMPARE) takes the served sigmoid in
    the cmp mix term (_cmps). Unset, it is hc_decode_mix, untagged.
    TPU_QWEN4_HC_DECODE_INJECT_FOLD (q38 INJ-MXU, numerics-changing) needs
    TPU_QWEN4_HC_DECODE_WIDE=1: W1 takes the injection logits from its down
    projection (_w1f); with WIDE 0, 2 or 3 it is refused.
    TPU_QWEN4_HC_DECODE_W1_SCHED=1 (q38 HCK) needs TPU_QWEN4_HC_DECODE_WIDE=1:
    the W1 kernel runs its schedule v2 (_w1s / _w1fs); refused otherwise.
    """
    wide = envs.TPU_QWEN4_HC_DECODE_WIDE
    fold = envs.TPU_QWEN4_HC_DECODE_INJECT_FOLD
    sched = envs.TPU_QWEN4_HC_DECODE_W1_SCHED == "1"; _hcovl_refuse(wide, fold, sched)  # q38 HCOVL (TPU_QWEN4_HC_DECODE_W1_OVL)
    if fold and wide != 1:
        raise ValueError(
            "TPU_QWEN4_HC_DECODE_INJECT_FOLD needs TPU_QWEN4_HC_DECODE_WIDE=1 "
            f"(got {wide})"
        )
    if sched and wide != 1:
        raise ValueError(
            "TPU_QWEN4_HC_DECODE_W1_SCHED=1 needs TPU_QWEN4_HC_DECODE_WIDE=1 "
            f"(got {wide})"
        )
    if wide:
        if wide not in WIDE_MODES:
            raise ValueError(
                f"TPU_QWEN4_HC_DECODE_WIDE={wide}: expected 0 (off), 1, 2 or 3"
            )
        cmp_set = envs.TPU_QWEN4_HC_DECODE_COMPARE
        if cmp_set or envs.TPU_QWEN4_HC_DECODE_COMPARE_SIGMOID:
            raise ValueError(
                "TPU_QWEN4_HC_DECODE_WIDE and TPU_QWEN4_HC_DECODE_COMPARE are "
                "exclusive"
            )
        if sched:
            tag = "_w1fs" if fold else "_w1s"
            _log_w1_sched(tag)
            return _hcovl_pick((
                functools.partial(hc_decode_mix_wide_auto, mode=1, fold=fold, sched=True),
                tag,
            ), fold)
        if fold:
            return functools.partial(hc_decode_mix_wide_auto, mode=1, fold=True), "_w1f"
        return functools.partial(hc_decode_mix_wide_auto, mode=wide), f"_w{wide}"
    if envs.TPU_QWEN4_HC_DECODE_COMPARE_SIGMOID:
        if not envs.TPU_QWEN4_HC_DECODE_COMPARE:
            raise ValueError(
                "TPU_QWEN4_HC_DECODE_COMPARE_SIGMOID needs "
                "TPU_QWEN4_HC_DECODE_COMPARE=1"
            )
        return functools.partial(hc_decode_mix_auto, sigmoid=True), "_cmps"
    if envs.TPU_QWEN4_HC_DECODE_COMPARE:
        return hc_decode_mix_auto, "_cmp"
    return hc_decode_mix, ""


@functools.cache
def build_decode_mix_op(branches: int, hidden: int, eps: float, inject: bool):
    """Register the fused decode HC mix; callers gate it on decode_token_tile.

    Returns ``(mixed, injection)`` with ``inject`` (the combine's f32 gate,
    from the same normalized input), else ``mixed`` only.
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    max_tile = envs.TPU_QWEN4_HC_DECODE_TILE_ROWS
    static = dict(branches=branches, hidden=hidden, eps=eps, max_tile=max_tile)
    mix, cmp_tag = _decode_mix_choice()
    if inject:

        def core(
            x: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            inject_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return mix(x, weight, down, up, inject_weight, **static)

    else:

        def core(
            x: jax.Array, weight: jax.Array, down: jax.Array, up: jax.Array
        ) -> jax.Array:
            return mix(x, weight, down, up, **static)[0]

    op = pallas.jax_op(
        f"qwen4_exp::hc_decode_c{branches}_h{hidden}_e{eps_tag}"
        f"{'_inj' if inject else ''}{f'_t{max_tile}' if max_tile else ''}"
        f"{cmp_tag}_v1",
        core,
    )

    def mixed_like(x):
        return x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16)

    if inject:

        @op.register_fake
        def fake(x, weight, down, up, inject_weight):
            gate = x.new_empty((x.shape[0], branches), dtype=torch.float32)
            return mixed_like(x), gate

    else:

        @op.register_fake
        def fake(x, weight, down, up):
            return mixed_like(x)

    return op


@functools.cache
def build_decode_combine_mix_op(
    branches: int, hidden: int, eps: float, inject: bool = True
):
    """The previous HC's combine fused ahead of this HC's decode mix.

    Returns ``(mixed, injection, combined)``, or ``(mixed, combined)`` without
    ``inject`` (the final mixer); ``combined`` is the hyper input this HC
    mixed (the next combine's residual).
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    max_tile = envs.TPU_QWEN4_HC_DECODE_TILE_ROWS
    static = dict(branches=branches, hidden=hidden, eps=eps, max_tile=max_tile)
    tile_tag = f"_t{max_tile}" if max_tile else ""
    mix, impl_tag = _decode_mix_choice()
    tile_tag += impl_tag
    if inject:

        def core(
            residual: jax.Array,
            block: jax.Array,
            prev_injection: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            inject_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return mix(
                residual,
                weight,
                down,
                up,
                inject_weight,
                block=block,
                prev_injection=prev_injection,
                **static,
            )

        name = (
            f"qwen4_exp::hc_decode_combine_c{branches}_h{hidden}_e{eps_tag}"
            f"{tile_tag}_v1"
        )
    else:

        def core(
            residual: jax.Array,
            block: jax.Array,
            prev_injection: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            mixed, _, combined = mix(
                residual,
                weight,
                down,
                up,
                block=block,
                prev_injection=prev_injection,
                **static,
            )
            return mixed, combined

        name = (
            f"qwen4_exp::hc_decode_combine_c{branches}_h{hidden}_e{eps_tag}"
            f"_noinj{tile_tag}_v1"
        )

    op = pallas.jax_op(name, core)

    def mixed_like(residual):
        return residual.new_empty((residual.shape[0], hidden), dtype=torch.bfloat16)

    def combined_like(residual):
        return residual.new_empty(residual.shape, dtype=torch.bfloat16)

    if inject:

        @op.register_fake
        def fake(residual, block, prev_injection, weight, down, up, inject_weight):
            gate = residual.new_empty(
                (residual.shape[0], branches), dtype=torch.float32
            )
            return mixed_like(residual), gate, combined_like(residual)

    else:

        @op.register_fake
        def fake(residual, block, prev_injection, weight, down, up):
            return mixed_like(residual), combined_like(residual)

    return op


@functools.cache
def build_prefill_inj_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    token_tile: int,
    partial: bool = False,
    norm_impl: str = "vpu",
    down_asm: bool = False,
):
    """TPU_QWEN4_HC_PREFILL_FUSED_MIX: prefill HC mix returning ``(mixed,
    injection)``; ``norm`` stays on chip. Callers gate it to whole tiles.
    ``down_asm``: TPU_QWEN4_HC_PREFILL_DOWN_ASM."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    def core(
        x: jax.Array,
        weight: jax.Array,
        down: jax.Array,
        up: jax.Array,
        inject_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return hc_prefill_mix(
            x,
            weight,
            down,
            up,
            inject_weight,
            branches=branches,
            hidden=hidden,
            eps=eps,
            token_tile=token_tile,
            partial=partial,
            norm_impl=norm_impl,
            down_asm=down_asm,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_prefill_inj_c{branches}_h{hidden}_m{token_tile}_e{eps_tag}"
        f"{'_p' if partial else ''}{'' if norm_impl == 'vpu' else '_n' + norm_impl}"
        f"{'_da' if down_asm else ''}_v1",
        core,
    )

    @op.register_fake
    def fake(x, weight, down, up, inject_weight):
        return (
            x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16),
            x.new_empty((x.shape[0], branches), dtype=torch.float32),
        )

    return op


@functools.cache
def build_prefill_combine_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    token_tile: int,
    partial: bool = False,
    norm_impl: str = "vpu",
    reread: bool = False,
    down_asm: bool = False,
):
    """The previous HC's combine fused ahead of this HC's prefill mix.

    Returns ``(mixed, injection, combined)``; ``combined`` is the hyper input
    this HC mixed (the next combine's residual). ``reread``: the norm reads
    the combined rows back from VMEM (TPU_QWEN4_HC_PREFILL_FOLD); ``down_asm``:
    TPU_QWEN4_HC_PREFILL_DOWN_ASM.
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    def core(
        residual: jax.Array,
        block: jax.Array,
        prev_injection: jax.Array,
        weight: jax.Array,
        down: jax.Array,
        up: jax.Array,
        inject_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return hc_prefill_mix(
            residual,
            weight,
            down,
            up,
            inject_weight,
            branches=branches,
            hidden=hidden,
            eps=eps,
            token_tile=token_tile,
            block=block,
            prev_injection=prev_injection,
            partial=partial,
            norm_impl=norm_impl,
            reread=reread,
            down_asm=down_asm,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_prefill_combine_c{branches}_h{hidden}_m{token_tile}"
        f"_e{eps_tag}{'_p' if partial else ''}"
        f"{'' if norm_impl == 'vpu' else '_n' + norm_impl}"
        f"{'_rr' if reread else ''}{'_da' if down_asm else ''}_v1",
        core,
    )

    @op.register_fake
    def fake(residual, block, prev_injection, weight, down, up, inject_weight):
        tokens = residual.shape[0]
        return (
            residual.new_empty((tokens, hidden), dtype=torch.bfloat16),
            residual.new_empty((tokens, branches), dtype=torch.float32),
            residual.new_empty(residual.shape, dtype=torch.bfloat16),
        )

    return op


# q38 HCOVL BEGIN (DSTEP-CLIMB-67 / HCOVL-BUILD-1, 2026-12-06): TPU_QWEN4_HC_DECODE_W1_OVL (default off; compile-hashed;
# envs.py). Read in _decode_mix_choice only (the refusal on its W1_SCHED line, the pick on its schedule-v2 return). Off
# ("" / "0"): _hcovl_refuse returns at once and _hcovl_pick returns its argument unchanged, so the key-off choice is the
# object today's lines build. Pattern = q38 HCNT's _hcnt_refuse / _log_hcnt / _hcnt_pick (b3 form, DSTEP-CLIMB-60; credited).
import os  # noqa: E402


def _hcovl_refuse(wide, fold, sched) -> None:
    """q38 HCOVL: TPU_QWEN4_HC_DECODE_W1_OVL ("h" / "hu") needs TPU_QWEN4_HC_DECODE_WIDE=1,
    TPU_QWEN4_HC_DECODE_INJECT_FOLD=1 and TPU_QWEN4_HC_DECODE_W1_SCHED=1, and is refused together with
    TPU_QWEN4_HC_DECODE_FP8 (q38 K5; read as hyperconnection.py reads it). Off ("" / "0", the default): returns at once."""
    ovl = envs.TPU_QWEN4_HC_DECODE_W1_OVL
    if ovl in ("", "0"):
        return
    fp8 = os.environ.get("TPU_QWEN4_HC_DECODE_FP8", "").strip()
    if wide != 1 or not fold or not sched or fp8 not in ("", "0"):
        raise ValueError(
            f"TPU_QWEN4_HC_DECODE_W1_OVL={ovl} needs TPU_QWEN4_HC_DECODE_WIDE=1, TPU_QWEN4_HC_DECODE_INJECT_FOLD=1 and "
            "TPU_QWEN4_HC_DECODE_W1_SCHED=1, and is refused together with TPU_QWEN4_HC_DECODE_FP8 "
            f"(got WIDE={wide}, INJECT_FOLD={int(bool(fold))}, W1_SCHED={int(bool(sched))}, FP8={fp8 or 'unset'})"
        )


@functools.cache
def _log_w1_ovl(ovl: str, tag: str) -> None:
    """q38 HCOVL runtime engagement line (once per value per process = per TP rank, at decode HC op build: model
    construction, so it prints on a warm compile cache too), through the HCK logger with the rank identity."""
    what = "h write-back after the up wait" + (" + per-branch up copies" if ovl == "hu" else "")
    msg = (
        f"q38 HCOVL: TPU_QWEN4_HC_DECODE_W1_OVL={ovl} engaged: hc_decode_wide_ovl mode 1 schedule v2 with "
        f"{what}, op tag {tag},"
    )
    _hck_logger.info(msg + _hck_rank_fields())


def _hcovl_pick(choice, fold):
    """q38 HCOVL: the schedule-v2 choice of _decode_mix_choice, or with TPU_QWEN4_HC_DECODE_W1_OVL "h" / "hu" the
    hc_decode_wide_ovl.py kernel (kernel names gain the value after the "s") with the op tag + the value.
    Off ("" / "0", the default): ``choice`` unchanged (the same object)."""
    ovl = envs.TPU_QWEN4_HC_DECODE_W1_OVL
    if ovl in ("", "0"):
        return choice
    from vllm_torchtpu.kernels.qwen4_exp import hc_decode_wide_ovl

    tag = choice[1] + ovl
    _log_w1_ovl(ovl, tag)
    return (
        functools.partial(hc_decode_wide_ovl.hc_decode_mix_wide_auto, mode=1, fold=fold, sched=True, ovl=ovl),
        tag,
    )
# q38 HCOVL END
