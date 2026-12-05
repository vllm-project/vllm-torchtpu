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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/vllm_adapter.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""Torch custom-op boundaries for Qwen TPU kernels."""

import functools
import hashlib

import jax
import torch
from jax.experimental.pallas import tpu as pltpu
from torch_tpu._internal import pallas

from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode import hc_decode_mix
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode_cmp import (
    cmp_applies,
    hc_decode_mix_auto,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode_wide import (
    MODES as WIDE_MODES,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode_wide import (
    hc_decode_mix_wide_auto,
    wide_applies,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode_wide import (
    logger as _hck_logger,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode_wide import (
    rank_fields as _hck_rank_fields,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_norm import _normalize
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_prefill_fused import (
    hc_prefill_mix,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_resources import HcHardware
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_up import _up_epilogue

from ..kernels.gated_residual import gated_residual_fn
from ..kernels.hc_full import _combine_full_mix, _full_mix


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
):
    """``up_t``: the kernel reads the up projection as its [low rank, width]
    transpose, taken inside the op unless ``up_transposed`` is already set;
    ``inject``: it also takes the combine's gate weight and returns the BF16 gate
    projection [tokens, branches] in place of the normalized input."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    norm_impl = _hc_prefill_norm()
    kernel_up_t = up_t or up_transposed
    static = dict(
        branches=branches,
        hidden=hidden,
        eps=eps,
        token_tile=token_tile,
        up_t=kernel_up_t,
        hardware=hardware,
        norm_impl=norm_impl,
        partial=partial,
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
        f"_l{_hardware_tag(hardware)}_ut{int(up_transposed)}"
        f"{'_upt' if up_t else ''}{'_inj' if inject else ''}"
        f"{'_p' if partial else ''}"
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
):
    """``(mixed, norm, combined)``: the gated residual merge, then the full mix
    (``inject``: the gate projection in place of ``norm``, as ``build_full_mix_op``)."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]

    norm_impl = _hc_prefill_norm()
    kernel_up_t = up_t or up_transposed
    static = dict(
        branches=branches,
        hidden=hidden,
        eps=eps,
        token_tile=token_tile,
        up_t=kernel_up_t,
        hardware=hardware,
        norm_impl=norm_impl,
        partial=partial,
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
        f"_l{_hardware_tag(hardware)}_ut{int(up_transposed)}"
        f"{'_upt' if up_t else ''}{'_inj' if inject else ''}"
        f"{'_p' if partial else ''}"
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


@functools.cache
def _log_w1_sched(tag: str) -> None:
    """Log TPU_QWEN4_HC_DECODE_W1_SCHED engagement once per tag per rank."""
    msg = (
        "TPU_QWEN4_HC_DECODE_W1_SCHED=1 engaged: hc_decode_wide mode 1 "
        f"schedule v2 (all copies at entry, one-pass B2), op tag {tag},"
    )
    _hck_logger.info(msg + _hck_rank_fields())


def hc_decode_mix_by_rows(
    x,
    weight,
    down,
    up,
    inject_weight=None,
    *,
    branches: int,
    hidden: int,
    eps: float,
    block=None,
    prev_injection=None,
    max_tile=0,
    interpret=False,
):
    """VLLM_TPU_HC_DECODE_AUTO: the decode HC mix kernel chosen per bucket on its
    concrete row count. Rows where ``wide_applies`` (160..511) run hc_decode_wide
    mode 1 with the INJ-MXU fold and schedule v2 (TPU_QWEN4_HC_DECODE_WIDE=1
    INJECT_FOLD=1 W1_SCHED=1, the c192 served form); other rows run the cmp
    kernel where ``cmp_applies``, else the served ``hc_decode_mix``. Same
    arguments and returns as either kernel."""
    kw = dict(
        branches=branches,
        hidden=hidden,
        eps=eps,
        block=block,
        prev_injection=prev_injection,
        max_tile=max_tile,
        interpret=interpret,
    )
    if wide_applies(x.shape[0]):
        return hc_decode_mix_wide_auto(
            x, weight, down, up, inject_weight, mode=1, fold=True, sched=True, **kw
        )
    return hc_decode_mix_auto(x, weight, down, up, inject_weight, **kw)


def _fp4_cmp_rows(rows: int, auto: bool) -> bool:
    """Whether an FP4-armed decode HC op runs the FP4 cmp kernel on ``rows``:
    where ``cmp_applies``, except (VLLM_TPU_HC_DECODE_AUTO) where the BF16 wide
    kernel applies, which is faster there."""
    return cmp_applies(rows) and not (auto and wide_applies(rows))


def _decode_mix_choice(
    *,
    cmp: bool = False,
    wide: int = 0,
    inject_fold: bool = False,
    w1_sched: bool = False,
    wide_min_rows: int = 0,
    auto: bool = False,
):
    """Select the fused decode HC mix kernel and its op-name tag."""
    if auto:
        _log_w1_sched("_auto")
        return hc_decode_mix_by_rows, "_auto"
    if inject_fold and wide != 1:
        raise ValueError(
            "TPU_QWEN4_HC_DECODE_INJECT_FOLD needs TPU_QWEN4_HC_DECODE_WIDE=1 "
            f"(got {wide})"
        )
    if w1_sched and wide != 1:
        raise ValueError(
            "TPU_QWEN4_HC_DECODE_W1_SCHED=1 needs TPU_QWEN4_HC_DECODE_WIDE=1 "
            f"(got {wide})"
        )
    if wide:
        if wide not in WIDE_MODES:
            raise ValueError(
                f"TPU_QWEN4_HC_DECODE_WIDE={wide}: expected 0 (off), 1, 2 or 3"
            )
        if cmp:
            raise ValueError(
                "TPU_QWEN4_HC_DECODE_WIDE and TPU_QWEN4_HC_DECODE_COMPARE are exclusive"
            )
        mr_tag = f"_mr{wide_min_rows}" if wide_min_rows > 0 else ""
        mr_kw = {"min_rows": wide_min_rows} if wide_min_rows > 0 else {}
        if w1_sched:
            tag = ("_w1fs" if inject_fold else "_w1s") + mr_tag
            _log_w1_sched(tag)
            return (
                functools.partial(
                    hc_decode_mix_wide_auto,
                    mode=1,
                    fold=inject_fold,
                    sched=True,
                    **mr_kw,
                ),
                tag,
            )
        if inject_fold:
            return (
                functools.partial(hc_decode_mix_wide_auto, mode=1, fold=True, **mr_kw),
                f"_w1f{mr_tag}",
            )
        return (
            functools.partial(hc_decode_mix_wide_auto, mode=wide, **mr_kw),
            f"_w{wide}{mr_tag}",
        )
    if cmp:
        return hc_decode_mix_auto, "_cmp"
    return hc_decode_mix, ""


@functools.cache
def build_decode_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    inject: bool,
    up_transposed: bool = False,
    max_tile: int = 0,
    cmp: bool = False,
    wide: int = 0,
    inject_fold: bool = False,
    w1_sched: bool = False,
    up_t: bool = False,
    wide_min_rows: int = 0,
    fp4: bool = False,
    auto: bool = False,
):
    """Register the fused decode HC mix; callers gate it on decode_token_tile.

    ``fp4`` (QWEN4_EXP_FP4_DENSE): the op also takes FP4 copies of the mix
    weights (``down4`` float4 [lowrank, W], ``down_s`` f32 [lowrank], ``up4``
    float4 [W, lowrank], ``up_s`` f32 [W]) after its BF16 operands, and buckets
    where ``cmp_applies`` run the cmp kernel on them; other buckets run the BF16
    weights as before. The choice is static per lowered bucket.

    Returns ``(mixed, injection)`` with ``inject`` (the combine's f32 gate,
    from the same normalized input), else ``mixed`` only.
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    mix, impl_tag = _decode_mix_choice(
        cmp=cmp,
        wide=wide,
        inject_fold=inject_fold,
        w1_sched=w1_sched,
        wide_min_rows=wide_min_rows,
        auto=auto,
    )
    if cmp or wide or auto:
        static: dict = dict(
            branches=branches, hidden=hidden, eps=eps, max_tile=max_tile
        )
        _up = _up_operand(up_transposed)
        up_t_tag = ""
    else:
        kernel_up_t = up_t or up_transposed
        static = dict(
            branches=branches,
            hidden=hidden,
            eps=eps,
            max_tile=max_tile,
            up_transposed=kernel_up_t,
        )
        _up = _up_operand(up_t and not up_transposed)
        up_t_tag = "_upt" if up_t else ""
    tile_tag = f"_r{max_tile}" if max_tile else ""
    if inject:

        def core(
            x: jax.Array,
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            inject_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return mix(x, weight, down, _up(up), inject_weight, **static)

    else:

        def core(
            x: jax.Array, weight: jax.Array, down: jax.Array, up: jax.Array
        ) -> jax.Array:
            return mix(x, weight, down, _up(up), **static)[0]

    if fp4:
        bf16_core = core
        w4 = dict(branches=branches, hidden=hidden, eps=eps)
        if inject:

            def core(
                x: jax.Array,
                weight: jax.Array,
                down: jax.Array,
                up: jax.Array,
                inject_weight: jax.Array,
                down4: jax.Array,
                down_s: jax.Array,
                up4: jax.Array,
                up_s: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                if _fp4_cmp_rows(x.shape[0], auto):
                    return hc_decode_mix_auto(
                        x, weight, down4, up4, inject_weight,
                        down_s=down_s, up_s=up_s, **w4,
                    )
                return bf16_core(x, weight, down, up, inject_weight)

        else:

            def core(
                x: jax.Array,
                weight: jax.Array,
                down: jax.Array,
                up: jax.Array,
                down4: jax.Array,
                down_s: jax.Array,
                up4: jax.Array,
                up_s: jax.Array,
            ) -> jax.Array:
                if _fp4_cmp_rows(x.shape[0], auto):
                    return hc_decode_mix_auto(
                        x, weight, down4, up4, down_s=down_s, up_s=up_s, **w4
                    )[0]
                return bf16_core(x, weight, down, up)

    op = pallas.jax_op(
        f"qwen4_exp::hc_decode_c{branches}_h{hidden}_e{eps_tag}"
        f"{'_inj' if inject else ''}_ut{int(up_transposed)}{up_t_tag}"
        f"{tile_tag}{impl_tag}{'_w4' if fp4 else ''}_v1",
        core,
    )

    def mixed_like(x):
        return x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16)

    if inject:

        def fake_inj(x):
            gate = x.new_empty((x.shape[0], branches), dtype=torch.float32)
            return mixed_like(x), gate

        if fp4:

            @op.register_fake
            def fake(x, weight, down, up, inject_weight, down4, down_s, up4, up_s):
                return fake_inj(x)

        else:

            @op.register_fake
            def fake(x, weight, down, up, inject_weight):
                return fake_inj(x)

    elif fp4:

        @op.register_fake
        def fake(x, weight, down, up, down4, down_s, up4, up_s):
            return mixed_like(x)

    else:

        @op.register_fake
        def fake(x, weight, down, up):
            return mixed_like(x)

    return op


@functools.cache
def build_decode_combine_mix_op(
    branches: int,
    hidden: int,
    eps: float,
    up_transposed: bool = False,
    inject: bool = True,
    max_tile: int = 0,
    cmp: bool = False,
    wide: int = 0,
    inject_fold: bool = False,
    w1_sched: bool = False,
    up_t: bool = False,
    wide_min_rows: int = 0,
    fp4: bool = False,
    auto: bool = False,
):
    """The previous HC's combine fused ahead of this HC's decode mix.

    ``fp4``: as ``build_decode_mix_op``'s, the FP4 operands after the BF16 ones.

    Returns ``(mixed, injection, combined)`` when ``inject`` is True, else
    ``(mixed, combined)``; ``combined`` is the hyper input this HC mixed.
    """
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    mix, impl_tag = _decode_mix_choice(
        cmp=cmp,
        wide=wide,
        inject_fold=inject_fold,
        w1_sched=w1_sched,
        wide_min_rows=wide_min_rows,
        auto=auto,
    )
    if cmp or wide or auto:
        static: dict = dict(
            branches=branches, hidden=hidden, eps=eps, max_tile=max_tile
        )
        _up = _up_operand(up_transposed)
        up_t_tag = ""
    else:
        kernel_up_t = up_t or up_transposed
        static = dict(
            branches=branches,
            hidden=hidden,
            eps=eps,
            max_tile=max_tile,
            up_transposed=kernel_up_t,
        )
        _up = _up_operand(up_t and not up_transposed)
        up_t_tag = "_upt" if up_t else ""
    tile_tag = f"_r{max_tile}" if max_tile else ""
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
                _up(up),
                inject_weight,
                block=block,
                prev_injection=prev_injection,
                **static,
            )

        op_name = (
            f"qwen4_exp::hc_decode_combine_c{branches}_h{hidden}_e{eps_tag}"
            f"_ut{int(up_transposed)}{up_t_tag}{tile_tag}{impl_tag}_v1"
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
                _up(up),
                block=block,
                prev_injection=prev_injection,
                **static,
            )
            return mixed, combined

        op_name = (
            f"qwen4_exp::hc_decode_combine_c{branches}_h{hidden}_e{eps_tag}"
            f"_noinj_ut{int(up_transposed)}{up_t_tag}{tile_tag}{impl_tag}_v1"
        )

    if fp4:
        bf16_core = core
        w4 = dict(branches=branches, hidden=hidden, eps=eps)
        op_name = op_name.removesuffix("_v1") + "_w4_v1"
        if inject:

            def core(
                residual: jax.Array,
                block: jax.Array,
                prev_injection: jax.Array,
                weight: jax.Array,
                down: jax.Array,
                up: jax.Array,
                inject_weight: jax.Array,
                down4: jax.Array,
                down_s: jax.Array,
                up4: jax.Array,
                up_s: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                if _fp4_cmp_rows(residual.shape[0], auto):
                    return hc_decode_mix_auto(
                        residual, weight, down4, up4, inject_weight,
                        block=block, prev_injection=prev_injection,
                        down_s=down_s, up_s=up_s, **w4,
                    )
                return bf16_core(
                    residual, block, prev_injection, weight, down, up, inject_weight
                )

        else:

            def core(
                residual: jax.Array,
                block: jax.Array,
                prev_injection: jax.Array,
                weight: jax.Array,
                down: jax.Array,
                up: jax.Array,
                down4: jax.Array,
                down_s: jax.Array,
                up4: jax.Array,
                up_s: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                if _fp4_cmp_rows(residual.shape[0], auto):
                    mixed, _, combined = hc_decode_mix_auto(
                        residual, weight, down4, up4,
                        block=block, prev_injection=prev_injection,
                        down_s=down_s, up_s=up_s, **w4,
                    )
                    return mixed, combined
                return bf16_core(residual, block, prev_injection, weight, down, up)

    op = pallas.jax_op(op_name, core)

    def mixed_like(residual):
        return residual.new_empty((residual.shape[0], hidden), dtype=torch.bfloat16)

    def combined_like(residual):
        return residual.new_empty(residual.shape, dtype=torch.bfloat16)

    if inject:

        def fake_inj(residual):
            gate = residual.new_empty(
                (residual.shape[0], branches), dtype=torch.float32
            )
            return mixed_like(residual), gate, combined_like(residual)

        if fp4:

            @op.register_fake
            def fake(
                residual, block, prev_injection, weight, down, up, inject_weight,
                down4, down_s, up4, up_s,
            ):
                return fake_inj(residual)

        else:

            @op.register_fake
            def fake(residual, block, prev_injection, weight, down, up, inject_weight):
                return fake_inj(residual)

    elif fp4:

        @op.register_fake
        def fake(residual, block, prev_injection, weight, down, up, down4, down_s, up4, up_s):
            return mixed_like(residual), combined_like(residual)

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
    up_transposed: bool = False,
    down_asm: bool = False,
):
    """TPU_QWEN4_HC_PREFILL_FUSED_MIX: prefill HC mix returning ``(mixed,
    injection)``; ``norm`` stays on chip. Callers gate it to whole tiles.
    ``down_asm``: TPU_QWEN4_HC_PREFILL_DOWN_ASM."""
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    _up = _up_operand(up_transposed)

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
            _up(up),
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
        f"_ut{int(up_transposed)}{'_p' if partial else ''}"
        f"{'' if norm_impl == 'vpu' else '_n' + norm_impl}"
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
    up_transposed: bool = False,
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
    _up = _up_operand(up_transposed)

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
            _up(up),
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
        f"_e{eps_tag}_ut{int(up_transposed)}{'_p' if partial else ''}"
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



@functools.cache
def build_hc_fp4_anchor_op(inject: bool):
    """QWEN4_EXP_FP4_DENSE: a zero that takes a fused decode mix's whole operand
    tuple (BF16 weights, then the FP4 copies).

    Buckets that do not take the fused decode mix add it to their hyper input,
    so every bucket's trace lifts the same module tensors in the same order at
    this HC; the shape-variant hand-over refuses a bucket whose inputs differ.
    The value is a constant: XLA folds it away."""
    if inject:

        def core(
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            inject_weight: jax.Array,
            down4: jax.Array,
            down_s: jax.Array,
            up4: jax.Array,
            up_s: jax.Array,
        ) -> jax.Array:
            return jax.numpy.zeros((), jax.numpy.bfloat16)

    else:

        def core(
            weight: jax.Array,
            down: jax.Array,
            up: jax.Array,
            down4: jax.Array,
            down_s: jax.Array,
            up4: jax.Array,
            up_s: jax.Array,
        ) -> jax.Array:
            return jax.numpy.zeros((), jax.numpy.bfloat16)

    op = pallas.jax_op(
        f"qwen4_exp::hc_fp4_anchor{'_inj' if inject else ''}_v1", core
    )

    if inject:

        @op.register_fake
        def fake(weight, down, up, inject_weight, down4, down_s, up4, up_s):
            return weight.new_zeros((), dtype=torch.bfloat16)

    else:

        @op.register_fake
        def fake(weight, down, up, down4, down_s, up4, up_s):
            return weight.new_zeros((), dtype=torch.bfloat16)

    return op
