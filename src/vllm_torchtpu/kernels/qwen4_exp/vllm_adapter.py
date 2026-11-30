# SPDX-License-Identifier: Apache-2.0
"""Torch custom-op boundaries for Qwen TPU kernels."""

import functools
import hashlib

import jax
import torch
from jax.experimental.pallas import tpu as pltpu
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.gated_residual import gated_residual_fn
from vllm_torchtpu.kernels.qwen4_exp.hc_decode import hc_decode_mix
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_cmp import hc_decode_mix_auto
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_wide import (
    MODES as WIDE_MODES,
)
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_wide import (
    hc_decode_mix_wide_auto,
)
from vllm_torchtpu.kernels.qwen4_exp.hc_decode_wide import (
    logger as _hck_logger,
)
from vllm_torchtpu.kernels.qwen4_exp.hc_full import _combine_full_mix, _full_mix
from vllm_torchtpu.kernels.qwen4_exp.hc_norm import _normalize
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_cmp import hc_prefill_mix_cmp
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_fused import hc_prefill_mix
from vllm_torchtpu.kernels.qwen4_exp.hc_resources import HcHardware
from vllm_torchtpu.kernels.qwen4_exp.hc_up import _up_epilogue


def current_hc_hardware() -> HcHardware | None:
    """Read layout only after worker TPU initialization; never claim a device."""
    # torch_tpu registers this public module dynamically.
    # pyrefly: ignore[missing-attribute]
    if (
        not getattr(torch, "tpu", None)
        or not torch.tpu.is_initialized()
        or not pltpu.is_tpu_device()
    ):
        return None
    return HcHardware.from_tpu_info(pltpu.get_tpu_info())


def _hardware_tag(hardware: HcHardware | None) -> str:
    return hashlib.sha1(repr(hardware).encode()).hexdigest()[:12]


@functools.cache
def build_gated_residual_op(
    branches: int,
    hidden: int,
    token_tile: int,
    hardware: HcHardware | None = None,
    partial: bool = False,
):
    op = pallas.jax_op(
        f"qwen4_exp::gated_residual_b{branches}_h{hidden}_m{token_tile}"
        f"_l{_hardware_tag(hardware)}{'_p' if partial else ''}_v2",
        gated_residual_fn(branches, hidden, token_tile, hardware, partial=partial),
    )

    @op.register_fake
    def fake(residual, block, gates):
        return residual.new_empty(residual.shape)

    return op


def _hc_prefill_norm() -> str:
    """TPU_QWEN4_HC_PREFILL_NORM, lower-cased (the full-mix norm variant)."""
    return (envs.TPU_QWEN4_HC_PREFILL_NORM or "vpu").lower()


def _up_operand(up_t: bool):
    """The kernel's up operand from the checkpoint's [width, low rank] weight.

    Transposing here rather than at the Torch call site keeps every graph's
    operands (and their first-use order) the checkpoint parameters.
    """
    return (lambda up: up.T) if up_t else (lambda up: up)


@functools.cache
def build_full_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    token_tile: int,
    hardware: HcHardware | None = None,
    up_t: bool = False,
    inject: bool = False,
    up_transposed: bool = False,
    partial: bool = False,
    norm_impl: str | None = None,
):
    """``up_t``: the kernel reads the up projection as its [low rank, width]
    transpose, taken inside the op unless ``up_transposed`` is already set;
    ``inject``: it also takes the combine's gate weight and returns the BF16 gate
    projection [tokens, branches] in place of the normalized input."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    if norm_impl is None:
        norm_impl = _hc_prefill_norm()
    kernel_up_t = up_t or up_transposed
    static = dict(
        branches=branches,
        hidden=hidden,
        eps=eps,
        token_tile=token_tile,
        up_t=kernel_up_t,
        hardware=hardware,
        partial=partial,
        norm_impl=norm_impl,
    )
    _up = _up_operand(up_t and not up_transposed)
    # torch.library.infer_schema takes explicit tensor parameters only.
    if inject:

        def core(
            x: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            inject_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _full_mix(x, weight, down, _up(up), inject_weight, **static)

    else:

        def core(
            x: jax.Array, weight: jax.Array, down: jax.Array, up: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return _full_mix(x, weight, down, _up(up), **static)

    op = pallas.jax_op(
        f"qwen4_exp::hc_full_c{branches}_h{hidden}_m{token_tile}_e{eps_tag}"
        f"_l{_hardware_tag(hardware)}_ut{int(up_transposed)}{'_p' if partial else ''}"
        f"{'_upt' if up_t else ''}{'_inj' if inject else ''}"
        f"{'' if norm_impl == 'vpu' else '_n' + norm_impl}_v2",
        core,
    )

    @op.register_fake
    def fake(x, weight, down, up, inject_weight=None):
        return (
            x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16),
            x.new_empty(
                (x.shape[0], branches) if inject else x.shape, dtype=torch.bfloat16
            ),
        )

    return op


@functools.cache
def build_combine_full_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    token_tile: int,
    hardware: HcHardware | None = None,
    up_t: bool = False,
    inject: bool = False,
    up_transposed: bool = False,
    partial: bool = False,
    norm_impl: str | None = None,
):
    """``(mixed, norm, combined)``: the gated residual merge, then the full mix
    (``inject``: the gate projection in place of ``norm``, as ``build_full_mix_op``)."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    if norm_impl is None:
        norm_impl = _hc_prefill_norm()
    kernel_up_t = up_t or up_transposed
    static = dict(
        branches=branches,
        hidden=hidden,
        eps=eps,
        token_tile=token_tile,
        up_t=kernel_up_t,
        hardware=hardware,
        partial=partial,
        norm_impl=norm_impl,
    )
    _up = _up_operand(up_t and not up_transposed)
    if inject:

        def core(
            residual: jax.Array,
            block: jax.Array,
            gates: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            inject_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _combine_full_mix(
                residual, block, gates, weight, down, _up(up), inject_weight, **static
            )

    else:

        def core(
            residual: jax.Array,
            block: jax.Array,
            gates: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _combine_full_mix(
                residual, block, gates, weight, down, _up(up), **static
            )

    op = pallas.jax_op(
        f"qwen4_exp::hc_combine_full_c{branches}_h{hidden}_m{token_tile}_e{eps_tag}"
        f"_l{_hardware_tag(hardware)}_ut{int(up_transposed)}{'_p' if partial else ''}"
        f"{'_upt' if up_t else ''}{'_inj' if inject else ''}"
        f"{'' if norm_impl == 'vpu' else '_n' + norm_impl}_v2",
        core,
    )

    @op.register_fake
    def fake(residual, block, gates, weight, down, up, inject_weight=None):
        rows = residual.shape[0]
        return (
            residual.new_empty((rows, hidden), dtype=torch.bfloat16),
            residual.new_empty(
                (rows, branches) if inject else residual.shape, dtype=torch.bfloat16
            ),
            residual.new_empty(residual.shape, dtype=torch.bfloat16),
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
def build_up_epilogue_op(
    branches: int, hidden: int, token_tile: int, up_transposed: bool = False
):
    """Register a local JAX op; callers gate it to whole prefill tiles."""

    def core(mid: jax.Array, norm: jax.Array, weight: jax.Array) -> jax.Array:
        return _up_epilogue(
            mid,
            norm,
            weight,
            branches=branches,
            hidden=hidden,
            token_tile=token_tile,
            up_transposed=up_transposed,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_up_epilogue_c{branches}_h{hidden}_m{token_tile}"
        f"_ut{int(up_transposed)}_v1",
        core,
    )

    @op.register_fake
    def fake(mid, norm, weight):
        return mid.new_empty((mid.shape[0], hidden), dtype=torch.bfloat16)

    return op


_W1_SCHED_LOGGED: set[str] = set()
_WIDE_FLOOR_LOGGED: set[tuple[str, int]] = set()


def _decode_mix_choice():
    """Select fused decode HC mix implementation and its op-name tag.

    TPU_QWEN4_HC_DECODE_WIDE (0 = off; 1/2/3) selects hc_decode_wide.py;
    TPU_QWEN4_HC_DECODE_W1_SCHED=1 enables W1 schedule v2 (WIDE=1 only);
    TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS lowers the WIDE=1 floor down to 64 rows
    (WIDE=1 only). fold is strictly kept False (INJECT_FOLD is not exposed).
    """
    wide = envs.TPU_QWEN4_HC_DECODE_WIDE
    sched = envs.TPU_QWEN4_HC_DECODE_W1_SCHED == "1"
    floor = envs.TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS
    min_rows = int(floor) if floor else None
    if sched and wide != 1:
        raise ValueError(
            "TPU_QWEN4_HC_DECODE_W1_SCHED=1 needs TPU_QWEN4_HC_DECODE_WIDE=1 "
            f"(got {wide})"
        )
    if min_rows is not None and wide != 1:
        raise ValueError(
            f"TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS={floor} needs "
            f"TPU_QWEN4_HC_DECODE_WIDE=1 (got {wide})"
        )
    if wide:
        if wide not in WIDE_MODES:
            raise ValueError(
                f"TPU_QWEN4_HC_DECODE_WIDE={wide}: expected 0 (off), 1, 2 or 3"
            )
        if envs.TPU_QWEN4_HC_DECODE_COMPARE:
            raise ValueError(
                "TPU_QWEN4_HC_DECODE_WIDE and TPU_QWEN4_HC_DECODE_COMPARE are "
                "exclusive"
            )
        fl = {} if min_rows is None else {"min_rows": min_rows}
        sfx = "" if min_rows is None else f"l{min_rows}"
        if sched:
            tag = "_w1s" + sfx
            if tag not in _W1_SCHED_LOGGED:
                _W1_SCHED_LOGGED.add(tag)
                _hck_logger.info(
                    "HC_DECODE_W1_SCHED=1 engaged: hc_decode_wide mode 1 schedule v2, tag %s",
                    tag,
                )
            if fl and (tag, min_rows) not in _WIDE_FLOOR_LOGGED:
                _WIDE_FLOOR_LOGGED.add((tag, min_rows))
                _hck_logger.info(
                    "HC_DECODE_WIDE_MIN_ROWS=%d engaged: hc_decode_wide mode 1, tag %s",
                    min_rows,
                    tag,
                )
            return (
                functools.partial(
                    hc_decode_mix_wide_auto, mode=1, fold=False, sched=True, **fl
                ),
                tag,
            )
        tag = f"_w{wide}" + sfx
        if fl and (tag, min_rows) not in _WIDE_FLOOR_LOGGED:
            _WIDE_FLOOR_LOGGED.add((tag, min_rows))
            _hck_logger.info(
                "HC_DECODE_WIDE_MIN_ROWS=%d engaged: hc_decode_wide mode 1, tag %s",
                min_rows,
                tag,
            )
        return (
            functools.partial(hc_decode_mix_wide_auto, mode=wide, fold=False, **fl),
            tag,
        )
    if envs.TPU_QWEN4_HC_DECODE_COMPARE:
        return hc_decode_mix_auto, "_cmp"
    return hc_decode_mix, ""


@functools.cache
def build_decode_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    inject: bool,
    up_transposed: bool = False,
):
    """Register the fused decode HC mix; callers gate it on decode_token_tile.

    Returns ``(mixed, injection)`` with ``inject`` (the combine's f32 gate,
    from the same normalized input), else ``mixed`` only.
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    max_tile = envs.TPU_QWEN4_HC_DECODE_TILE_ROWS
    mix, cmp_tag = _decode_mix_choice()
    static: dict = dict(
        branches=branches, hidden=hidden, eps=eps, max_tile=max_tile
    )
    if mix is hc_decode_mix and up_transposed:
        static["up_transposed"] = True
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
        f"{'_inj' if inject else ''}_ut{int(up_transposed)}"
        f"{f'_t{max_tile}' if max_tile else ''}{cmp_tag}_v1",
        core,
    )

    @op.register_fake
    def fake(x, weight, down, up, *rest):
        del rest
        mixed = x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16)
        if inject:
            return mixed, x.new_empty((x.shape[0], branches), dtype=torch.float32)
        return mixed

    return op


@functools.cache
def build_decode_combine_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    up_transposed: bool = False,
    inject: bool = True,
):
    """The previous HC's combine fused ahead of this HC's decode mix.

    Returns ``(mixed, injection, combined)``, or ``(mixed, combined)`` without
    ``inject`` (the final mixer); ``combined`` is the hyper input this HC
    mixed (the next combine's residual).
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    max_tile = envs.TPU_QWEN4_HC_DECODE_TILE_ROWS
    static: dict = dict(
        branches=branches, hidden=hidden, eps=eps, max_tile=max_tile
    )
    mix, impl_tag = _decode_mix_choice()
    if mix is hc_decode_mix and up_transposed:
        static["up_transposed"] = True
    tile_tag = f"_ut{int(up_transposed)}" + (f"_t{max_tile}" if max_tile else "") + impl_tag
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
    cmp: bool = False,
    down_asm: bool = False,
):
    """TPU_QWEN4_HC_PREFILL_FUSED_MIX: prefill HC mix returning ``(mixed,
    injection)``; ``norm`` stays on chip. Callers gate it to whole tiles.
    ``cmp`` (TPU_QWEN4_HC_PREFILL_COMPARE): hc_prefill_cmp's kernel, which
    ignores ``norm_impl``. ``down_asm``: TPU_QWEN4_HC_PREFILL_DOWN_ASM."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    mix = hc_prefill_mix_cmp if cmp else hc_prefill_mix
    extra_kw = {"down_asm": True} if (not cmp and down_asm) else {}

    def core(
        x: jax.Array,
        weight: jax.Array,
        down: jax.Array,
        up: jax.Array,
        inject_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return mix(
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
            **extra_kw,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_prefill_inj_c{branches}_h{hidden}_m{token_tile}_e{eps_tag}"
        f"{'_p' if partial else ''}"
        f"{'_cmp' if cmp else '' if norm_impl == 'vpu' else '_n' + norm_impl}"
        f"{'_da' if (not cmp and down_asm) else ''}_v1",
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
    cmp: bool = False,
    reread: bool = False,
    down_asm: bool = False,
):
    """The previous HC's combine fused ahead of this HC's prefill mix.

    Returns ``(mixed, injection, combined)``; ``combined`` is the hyper input
    this HC mixed (the next combine's residual). ``cmp`` as in
    ``build_prefill_inj_mix_op``. ``reread``: the norm reads the combined rows
    back from VMEM (TPU_QWEN4_HC_PREFILL_FOLD); ``down_asm``:
    TPU_QWEN4_HC_PREFILL_DOWN_ASM.
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    mix = hc_prefill_mix_cmp if cmp else hc_prefill_mix
    extra_kw = {}
    if not cmp and reread:
        extra_kw["reread"] = True
    if not cmp and down_asm:
        extra_kw["down_asm"] = True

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
            branches=branches,
            hidden=hidden,
            eps=eps,
            token_tile=token_tile,
            block=block,
            prev_injection=prev_injection,
            partial=partial,
            norm_impl=norm_impl,
            **extra_kw,
        )

    op = pallas.jax_op(
        f"qwen4_exp::hc_prefill_combine_c{branches}_h{hidden}_m{token_tile}"
        f"_e{eps_tag}{'_p' if partial else ''}"
        f"{'_cmp' if cmp else '' if norm_impl == 'vpu' else '_n' + norm_impl}"
        f"{'_rr' if (not cmp and reread) else ''}"
        f"{'_da' if (not cmp and down_asm) else ''}_v1",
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
