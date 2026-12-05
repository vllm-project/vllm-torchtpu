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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/hyperconnection.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""Checkpoint-native [token, branch, hidden] HyperConnections.

Reuse the common checkpoint structure with a TPU-specific SiLU precision
boundary; the NVIDIA model owns CUDA kernels and is not imported here.
"""

import dataclasses
import math
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F
from vllm.models.qwen4_exp.common import hyperconnection as common_hc

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs, plan
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_prefill_policy import (
    AUTO_COMBINE_TILE,
    AUTO_MIN_TOKENS,
    AUTO_MIX_TILES,
    HcPrefillMode,
    select_mix_tile,
    validate_hc_prefill_mode,
)

from .kernels.hc_decode import (
    decode_fused_allows,
    decode_fused_max_rows,
    decode_tile_rows,
    decode_token_tile,
    decode_xla_applies,
    decode_xla_max_rows,
)

logger = init_logger(__name__)

GroupedGemmaRMSNorm = common_hc.GroupedGemmaRMSNorm
HyperConnectionBase = common_hc.HyperConnectionBase
HyperConnectionConfig = common_hc.HyperConnectionConfig


def sparse_core_all_gather_offload() -> bool:
    """Whether LIBTPU_INIT_ARGS turns on the SparseCore all-gather offload
    (the last setting of the flag wins, as in libtpu)."""
    enabled = False
    libtpu_args = os.environ.get(  # experimental-env-read: libtpu deploy flags
        "LIBTPU_INIT_ARGS", ""
    )
    for arg in libtpu_args.split():
        name, _, value = arg.partition("=")
        if name == "--xla_tpu_enable_sparse_core_collective_offload_all_gather":
            enabled = value.lower() in ("true", "1")
    return enabled


def prefill_full_variant() -> tuple[bool, bool]:
    """``(up_t, inject)`` of the prefill full-mix ops.

    Both variants are off while the SparseCore all-gather offload is on. With
    the offload (c32, >= 8 MiB, i.e. the sequence-parallel hidden gathers),
    either one corrupts served steps: the first non-finite hidden state is an
    SP 4096 step and spreads to every later row of the step; c32 GSM8K reads
    0.0114-0.583. With the offload off the same flags read
    0.9712 / 0.9719 (UP_T) and 0.9712 (UP_T + INJECT), and the kernels are
    bitwise equal to the default variant on TPU in isolation.
    """
    up_t = bool(plan.value("VLLM_TPU_HC_PREFILL_UP_T"))
    inject = bool(plan.value("VLLM_TPU_HC_PREFILL_INJECT"))
    if (up_t or inject) and sparse_core_all_gather_offload():
        logger.warning_once(
            "VLLM_TPU_HC_PREFILL_UP_T / VLLM_TPU_HC_PREFILL_INJECT are ignored "
            "while the SparseCore all-gather offload is on (corrupts outputs)."
        )
        return False, False
    return up_t, inject


def legacy_prefill_policy() -> bool:
    """VLLM_TPU_HC_PREFILL_TILE unset: the pre-auto prefill HC policy.

    The additional-config tiles (0 when absent) apply on whole tile pairs (the
    full mix and the combine at ``rows % (2 * tile) == 0``, the widest
    full-mix tile whose pairs divide the rows), the ops build without the
    hardware admission when the hardware is unknown, the SP shard aligns to
    twice the full-mix tile and the MTP draft keeps its prefill ops: the
    served routing of the za10q base.
    """
    return envs.VLLM_TPU_HC_PREFILL_TILE is None


def _full_tile(hc, rows: int, ops) -> int | None:
    """The full-mix tile of ``rows`` rows among ``ops`` (widest first)."""
    if getattr(hc, "_legacy_pairs", False):
        base = hc.prefill_full_tile
        if not base or rows < 2 * base:
            return None
        if getattr(hc, "_prefill_partial", False):
            return base if rows % 32 == 0 and base in ops else None
        step = getattr(hc, "_prefill_tile_step", 2 * base)
        if rows % step:
            return None
        if step == base:
            return next((tile for tile in ops if rows % tile == 0), None)
        return next((tile for tile in ops if rows % (2 * tile) == 0), None)
    return select_mix_tile(rows, ops)


def _same_tpu_bf16(reference: torch.Tensor, *tensors: torch.Tensor) -> bool:
    return reference.device.type == "tpu" and all(
        tensor.device == reference.device and tensor.dtype == torch.bfloat16
        for tensor in (reference, *tensors)
    )


class GatedResidual(common_hc.GatedResidual):
    """Match NVIDIA HC math with independent prefill and decode fusion choices.

    Auto captures hardware after worker initialization. A module constructed
    before initialization retains Torch fallback even after device transfer.
    Zero disables a component; positive tiles force only resource-safe routes.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        layer_idx: int | None = None,
        role: str | None = None,
        use_mix: bool = True,
        use_combine: bool = True,
        *,
        prefill_up_tile: int = 0,
        prefill_norm_tile: int = 0,
        prefill_full_tile: HcPrefillMode | None = None,
        prefill_combine_tile: HcPrefillMode | None = None,
    ) -> None:
        if prefill_up_tile and (prefill_up_tile < 128 or prefill_up_tile % 128):
            raise ValueError("HC prefill up tile must be a multiple of 128")
        if prefill_norm_tile and (prefill_norm_tile < 64 or prefill_norm_tile % 64):
            raise ValueError("HC prefill norm tile must be a multiple of 64")
        legacy = legacy_prefill_policy()
        if prefill_full_tile is None:
            tile = envs.VLLM_TPU_HC_PREFILL_TILE
            prefill_full_tile = 0 if tile is None else tile
        prefill_full_tile = validate_hc_prefill_mode(prefill_full_tile, full_mix=True)
        if prefill_combine_tile is None:
            prefill_combine_tile = prefill_full_tile
        prefill_combine_tile = validate_hc_prefill_mode(
            prefill_combine_tile, full_mix=False
        )
        super().__init__(
            config,
            layer_idx=layer_idx,
            role=role,
            use_mix=use_mix,
            use_combine=use_combine,
        )
        self.use_mix = use_mix
        self.use_combine = use_combine
        self.prefill_up_tile = prefill_up_tile
        self.prefill_norm_tile = prefill_norm_tile
        self.prefill_full_tile = prefill_full_tile
        self.prefill_combine_tile = prefill_combine_tile
        # Legacy tile pairs (see legacy_prefill_policy); never with "auto".
        self._legacy_pairs = legacy and isinstance(prefill_full_tile, int)
        wide = envs.VLLM_TPU_HC_PREFILL_WIDE_TILE
        if wide and isinstance(prefill_full_tile, int) and prefill_full_tile:
            if wide % prefill_full_tile or wide <= prefill_full_tile:
                raise ValueError(
                    "VLLM_TPU_HC_PREFILL_WIDE_TILE must be a larger multiple of "
                    "hc_prefill_full_tile"
                )
            full_tiles: tuple[int, ...] = (wide, prefill_full_tile)
        else:
            full_tiles = (
                AUTO_MIX_TILES if prefill_full_tile == "auto" else (prefill_full_tile,)
            )
        self._full_tiles = full_tiles
        self._combine_token_tile = (
            AUTO_COMBINE_TILE
            if prefill_combine_tile == "auto"
            else prefill_combine_tile
        )
        self._hardware = None
        self._up_transposed = False
        self._decode_disabled = False
        self._prefill_disabled = False
        self._prefill_up_op = None
        self._prefill_norm_op = None
        self._prefill_full_ops: dict[int, Callable] = {}
        self._prefill_combine_full_ops: dict[int, Callable] = {}
        self._prefill_combine_op = None
        self._prefill_inj_mix_op = None
        self._prefill_combine_mix_op = None
        self._prefill_fold_mix_op = None
        self._prefill_full_up_t = False
        self._prefill_inject = False
        self._prefill_fused_mix_enabled = bool(envs.TPU_QWEN4_HC_PREFILL_FUSED_MIX)
        base_tile = prefill_full_tile if isinstance(prefill_full_tile, int) else 0
        self._prefill_tile_step = (
            base_tile
            if (envs.TPU_QWEN4_HC_PREFILL_ODD_TILES or self._prefill_fused_mix_enabled)
            else 2 * base_tile
        )
        self._prefill_partial = bool(
            envs.TPU_QWEN4_HC_PREFILL_PARTIAL_TILE and base_tile
        )
        self._decode_mix_op = None
        self._tpu_decode_mix_op = None
        self._decode_combine_mix_op = None
        self._hcx_max_rows = decode_xla_max_rows()
        self._hcf_max_rows = decode_fused_max_rows()

        if (
            self.use_mix
            and envs.TPU_QWEN4_HC_DECODE_FUSED
            and self.config.hc_per_branch_norm
            and self.hidden_size % 128 == 0
            and hasattr(self, "input_mix_weight_down")
        ):
            self._build_decode_ops(up_transposed=False)

        if self.use_mix and prefill_norm_tile and self.config.hc_per_branch_norm:
            from .kernels.vllm_adapter import build_norm_op

            self._prefill_norm_op = build_norm_op(
                self.hc_count,
                self.hidden_size,
                self.hc_norm.variance_epsilon,
                prefill_norm_tile,
            )

        if self.use_mix and prefill_up_tile and hasattr(self, "input_mix_weight_up"):
            # Register before Dynamo traces forward; registration itself uses
            # Python inspect and cannot execute inside a compiled graph.
            from .kernels.vllm_adapter import (
                build_up_epilogue_op,
            )

            self._prefill_up_op = build_up_epilogue_op(
                self.hc_count, self.hidden_size, prefill_up_tile
            )

        if not (self.use_mix or self.use_combine) or not (
            (self.use_mix and prefill_full_tile)
            or (self.use_combine and prefill_combine_tile)
        ):
            return

        from vllm_torchtpu.models.qwen4_exp.experimental.kernels.vllm_adapter import (
            build_gated_residual_op,
            current_hc_hardware,
        )

        from .kernels.hc_resources import supports_residual

        # Worker initialization owns the device. Unknown layout/resources keep
        # the existing Torch path; CPU construction never initializes a TPU.
        hardware = current_hc_hardware()
        if self._legacy_pairs and hardware is not None:
            # The za10q kernels: no static admission (it rejects the served v7x
            # 256-row combine full mix, 65.8 MiB estimated) and a 60 MiB limit.
            hardware = dataclasses.replace(hardware, vmem_bytes=60 << 20, admit=False)
        self._hardware = hardware
        if self.use_combine and self._combine_token_tile:
            if (
                prefill_combine_tile != "auto"
                and hardware is not None
                and hardware.supported
                and self._combine_token_tile % hardware.row_alignment
            ):
                raise ValueError(
                    "HC prefill combine tile must be a multiple of "
                    f"{hardware.row_alignment} for {hardware}"
                )
            if supports_residual(
                self.hc_count, self.hidden_size, self._combine_token_tile, hardware
            ) or (
                self._legacy_pairs
                and self.hidden_size % 128 == 0
                and self._combine_token_tile % 128 == 0
            ):
                self._prefill_combine_op = (
                    build_gated_residual_op(
                        self.hc_count,
                        self.hidden_size,
                        self._combine_token_tile,
                        hardware,
                        partial=True,
                    )
                    if self._prefill_partial
                    else build_gated_residual_op(
                        self.hc_count,
                        self.hidden_size,
                        self._combine_token_tile,
                        hardware,
                    )
                )
            else:
                logger.warning_once(
                    "HC combine uses Torch: unsupported resources/layout "
                    "(branches=%s, hidden=%s, tile=%s, hardware=%s)",
                    self.hc_count,
                    self.hidden_size,
                    self._combine_token_tile,
                    hardware,
                )
        if self.use_mix and prefill_full_tile:
            if self.config.hc_per_branch_norm:
                up_t, inject = prefill_full_variant()
                self._prefill_full_up_t = up_t
                self._prefill_inject = (
                    inject and self.use_combine and hasattr(self, "block_inject_weight")
                )
                self._build_prefill_full_ops(hardware, up_transposed=False)
                reason = "unsupported resources/layout"
            else:
                reason = "full mix requires per-branch normalization"
            if not self._prefill_full_ops:
                logger.warning_once(
                    "HC full mix uses Torch: %s "
                    "(branches=%s, hidden=%s, lowrank=%s, tiles=%s, hardware=%s)",
                    reason,
                    self.hc_count,
                    self.hidden_size,
                    self.input_mix_weight_down.weight.shape[0],
                    full_tiles,
                    hardware,
                )

    @property
    def sp_tile_alignment(self) -> int:
        """Row multiple keeping explicit prefill Pallas kernels on one SP trace.

        Auto tiles gate on >= AUTO_MIN_TOKENS (1024) shard rows and are omitted
        so smaller SP shards stay on ROW_ALIGNMENT without padding.
        """
        tiles: list[int] = [self.prefill_up_tile, self.prefill_norm_tile]
        if self._legacy_pairs:
            # Whole full-mix tile pairs (or single tiles with ODD_TILES / FUSED_MIX).
            step = self._prefill_tile_step or (2 * self.prefill_full_tile)
            tiles.append(step)
            if isinstance(self.prefill_combine_tile, int):
                tiles.append(
                    self.prefill_combine_tile
                    if step == self.prefill_full_tile
                    else 2 * self.prefill_combine_tile
                )
            return math.lcm(1, *(tile for tile in tiles if tile))
        if (
            isinstance(self.prefill_full_tile, int)
            and self.prefill_full_tile
            and self._prefill_full_ops
        ):
            tiles.append(self.prefill_full_tile)
        if (
            isinstance(self.prefill_combine_tile, int)
            and self.prefill_combine_tile
            and self._prefill_combine_op is not None
        ):
            tiles.append(self.prefill_combine_tile)
        return math.lcm(1, *(tile for tile in tiles if tile))

    def _normalize(self, hyper_input, small_rows=False):
        if not self.config.hc_per_branch_norm:
            return super()._normalize(hyper_input)
        if (
            self._prefill_norm_op is not None
            and not small_rows
            and hyper_input.shape[0] >= self.prefill_norm_tile
            and hyper_input.shape[0] % self.prefill_norm_tile == 0
            and hyper_input.dtype == torch.bfloat16
            and self.hc_norm.weight.dtype == torch.bfloat16
        ):
            return self._prefill_norm_op(hyper_input, self.hc_norm.weight)

        # At prefill sizes, reshaping FP32 [tokens, HC*H] to [tokens, HC, H]
        # changes the TPU layout. Reducing contiguous branches separately
        # keeps the projection-native flat layout and fuses their variance.
        flat = hyper_input.float()
        normalized = []
        for branch in range(self.hc_count):
            start = branch * self.hidden_size
            values = flat[..., start : start + self.hidden_size]
            variance = values.square().mean(dim=-1, keepdim=True)
            normalized.append(
                values * torch.rsqrt(variance + self.hc_norm.variance_epsilon)
            )
        output = torch.cat(normalized, dim=-1)
        return (output * (1.0 + self.hc_norm.weight.float())).to(hyper_input.dtype)

    def _build_decode_ops(self, *, up_transposed: bool) -> None:
        from vllm_torchtpu.models.qwen4_exp.experimental.kernels.vllm_adapter import (
            build_decode_combine_mix_op,
            build_decode_mix_op,
        )

        inject = self.use_combine and hasattr(self, "block_inject_weight")
        eps = self.hc_norm.variance_epsilon
        max_tile = decode_tile_rows(envs.TPU_QWEN4_HC_DECODE_TILE_ROWS)
        cmp = bool(envs.TPU_QWEN4_HC_DECODE_COMPARE)
        wide = envs.TPU_QWEN4_HC_DECODE_WIDE
        wide_min_rows = envs.TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS
        inject_fold = bool(envs.TPU_QWEN4_HC_DECODE_INJECT_FOLD)
        w1_sched = envs.TPU_QWEN4_HC_DECODE_W1_SCHED == "1"
        up_t = bool(envs.TPU_QWEN4_HC_DECODE_UP_T)
        if envs.VLLM_TPU_HC_DECODE_AUTO:
            # hc-one-1204: the kernel is chosen per bucket on its row count
            # (vllm_adapter.hc_decode_mix_by_rows); the served kernel switches
            # do not apply.
            cmp, wide, wide_min_rows, inject_fold, w1_sched, up_t = (
                False, 0, 0, False, False, False,
            )
        extra_kw: dict = {}
        if envs.VLLM_TPU_HC_DECODE_AUTO:
            extra_kw["auto"] = True
        if up_transposed:
            extra_kw["up_transposed"] = True
        if up_t:
            extra_kw["up_t"] = True
        if max_tile:
            extra_kw["max_tile"] = max_tile
        if cmp:
            extra_kw["cmp"] = True
        if wide:
            extra_kw["wide"] = wide
            if wide_min_rows:
                extra_kw["wide_min_rows"] = wide_min_rows
        if inject_fold:
            extra_kw["inject_fold"] = True
        if w1_sched:
            extra_kw["w1_sched"] = True
        if getattr(self, "_fp4_operands", None) is not None:
            extra_kw["fp4"] = True
        self._decode_mix_op = build_decode_mix_op(
            self.hc_count, self.hidden_size, eps, inject, **extra_kw
        )
        self._tpu_decode_mix_op = self._decode_mix_op
        if inject or envs.TPU_QWEN4_HC_DECODE_FOLD:
            # Used by the preceding HC's combine_mix (attn -> mlp, and with
            # TPU_QWEN4_HC_DECODE_FOLD mlp -> next attn / final mixer).
            combine_kw = dict(extra_kw)
            if not inject:
                combine_kw["inject"] = False
            self._decode_combine_mix_op = build_decode_combine_mix_op(
                self.hc_count, self.hidden_size, eps, **combine_kw
            )

    def _build_prefill_full_ops(self, hardware, *, up_transposed: bool) -> None:
        from vllm_torchtpu.models.qwen4_exp.experimental.kernels.vllm_adapter import (
            build_combine_full_mix_op,
            build_full_mix_op,
            build_prefill_combine_mix_op,
            build_prefill_inj_mix_op,
        )

        from .kernels.hc_resources import supports_full_mix

        lowrank = self.input_mix_weight_down.weight.shape[0]
        eps = self.hc_norm.variance_epsilon
        if self._legacy_pairs:
            # The za10q base built these ops without the static VMEM admission
            # (it rejects the served v7x 256-row combine full mix, 65.8 MiB
            # estimated vs 64 MiB, which compiles and runs there).
            supports_full_mix = lambda *a, **k: True  # noqa: E731
        partial = self._prefill_partial
        has_variant = (
            self._prefill_full_up_t or self._prefill_inject or up_transposed or partial
        )
        self._prefill_full_ops = {
            tile: (
                build_full_mix_op(
                    self.hc_count,
                    self.hidden_size,
                    eps,
                    tile,
                    hardware,
                    up_t=self._prefill_full_up_t,
                    inject=self._prefill_inject,
                    up_transposed=up_transposed,
                    partial=partial,
                )
                if has_variant
                else build_full_mix_op(
                    self.hc_count, self.hidden_size, eps, tile, hardware
                )
            )
            for tile in self._full_tiles
            if (
                supports_full_mix(
                    self.hc_count,
                    self.hidden_size,
                    lowrank,
                    tile,
                    hardware,
                    up_t=self._prefill_full_up_t,
                    up_transposed=up_transposed,
                    inject=self._prefill_inject,
                )
                if (self._prefill_full_up_t or self._prefill_inject or up_transposed)
                else supports_full_mix(
                    self.hc_count, self.hidden_size, lowrank, tile, hardware
                )
            )
        }
        if (
            envs.VLLM_TPU_HC_PREFILL_COMBINE_MIX
            and self._prefill_full_ops
            and self.use_combine
            and hasattr(self, "block_inject_weight")
        ):
            self._prefill_combine_full_ops = {
                tile: build_combine_full_mix_op(
                    self.hc_count,
                    self.hidden_size,
                    eps,
                    tile,
                    hardware,
                    up_t=self._prefill_full_up_t,
                    inject=self._prefill_inject,
                    up_transposed=up_transposed,
                    partial=partial,
                )
                for tile in self._full_tiles
                if supports_full_mix(
                    self.hc_count,
                    self.hidden_size,
                    lowrank,
                    tile,
                    hardware,
                    up_t=self._prefill_full_up_t,
                    up_transposed=up_transposed,
                    combine=True,
                    inject=self._prefill_inject,
                )
            }
        self._prefill_inj_mix_op = None
        self._prefill_combine_mix_op = None
        self._prefill_fold_mix_op = None
        if (
            self._prefill_fused_mix_enabled
            and isinstance(self.prefill_full_tile, int)
            and self.prefill_full_tile
            and self.config.hc_per_branch_norm
            and self.hidden_size % 128 == 0
            and hasattr(self, "input_mix_weight_down")
            and self.use_combine
            and hasattr(self, "block_inject_weight")
        ):
            norm_impl = (envs.TPU_QWEN4_HC_PREFILL_NORM or "vpu").lower()
            down_asm = {"down_asm": True} if envs.TPU_QWEN4_HC_PREFILL_DOWN_ASM else {}
            self._prefill_inj_mix_op = build_prefill_inj_mix_op(
                self.hc_count,
                self.hidden_size,
                eps,
                self.prefill_full_tile,
                partial,
                norm_impl,
                up_transposed=up_transposed,
                **down_asm,
            )
            self._prefill_combine_mix_op = build_prefill_combine_mix_op(
                self.hc_count,
                self.hidden_size,
                eps,
                self.prefill_full_tile,
                partial,
                norm_impl,
                up_transposed=up_transposed,
                **down_asm,
            )
            if envs.TPU_QWEN4_HC_PREFILL_FOLD:
                self._prefill_fold_mix_op = build_prefill_combine_mix_op(
                    self.hc_count,
                    self.hidden_size,
                    eps,
                    self.prefill_full_tile,
                    partial,
                    norm_impl,
                    up_transposed=up_transposed,
                    reread=True,
                    **down_asm,
                )

    def disable_decode_fused(self):
        """Keep the unfused mix at every token count.

        For a module traced once for every token bucket (the MTP draft): the
        fused path is chosen by the token count while tracing, so that one
        graph could not serve buckets on the other side of the choice.
        """
        self._decode_disabled = True
        self._decode_mix_op = None
        self._tpu_decode_mix_op = None
        self._decode_combine_mix_op = None

    def disable_prefill_fused(self):
        """Disable token-count-dependent prefill HC Pallas ops on single graphs."""
        self._prefill_disabled = True
        self._prefill_full_ops = {}
        self._prefill_combine_full_ops = {}
        self._prefill_combine_op = None
        self._prefill_inj_mix_op = None
        self._prefill_combine_mix_op = None
        self._prefill_fold_mix_op = None
        self._prefill_up_op = None
        self._prefill_norm_op = None

    def transpose_up_weight(self) -> None:
        """Pre-transpose ``input_mix_weight_up.weight`` to ``[lowrank, hc*H]``.

        Eliminates per-step runtime HBM ``{0, 1} -> {1, 0}`` layout copies on
        ``[10240, 320]`` before Pallas/XLA HC projections while preserving
        module parameter order across shape-variant buckets.
        """
        if (
            not envs.VLLM_TPU_HC_UP_PRETRANSPOSE
            or not self.use_mix
            or not hasattr(self, "input_mix_weight_up")
            or self._up_transposed
        ):
            return
        w = self.input_mix_weight_up.weight
        self.input_mix_weight_up.weight = torch.nn.Parameter(
            w.data.transpose(0, 1).contiguous(),
            requires_grad=w.requires_grad,
        )
        self._up_transposed = True
        if not self._decode_disabled and self._decode_mix_op is not None:
            self._build_decode_ops(up_transposed=True)
        if not self._prefill_disabled and self._prefill_up_op is not None:
            from .kernels.vllm_adapter import (
                build_up_epilogue_op,
            )

            self._prefill_up_op = build_up_epilogue_op(
                self.hc_count,
                self.hidden_size,
                self.prefill_up_tile,
                up_transposed=True,
            )
        if (
            not self._prefill_disabled
            and self.prefill_full_tile
            and self.config.hc_per_branch_norm
            and (self._hardware is not None or self._legacy_pairs)
        ):
            self._build_prefill_full_ops(self._hardware, up_transposed=True)

    def _decode_weights(self):
        weights = (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        )
        if self.use_combine and hasattr(self, "block_inject_weight"):
            weights += (self.block_inject_weight.weight,)
        return weights

    def _decode_operands(self):
        """The fused decode ops' weight operands: the BF16 weights, then (when
        QWEN4_EXP_FP4_DENSE armed this module) their FP4 copies."""
        fp4 = getattr(self, "_fp4_operands", None)
        return self._decode_weights() + (fp4 if fp4 is not None else ())

    def _fp4_anchor(self, hyper_input):
        """``hyper_input`` plus a zero that takes ``_decode_operands()``, on the
        paths that do not run the fused decode mix: every bucket's trace then lifts
        this HC's weights and FP4 copies in the same order (QWEN4_EXP_FP4_DENSE;
        identity when not armed)."""
        if getattr(self, "_fp4_operands", None) is None:
            return hyper_input
        zero = self._fp4_anchor_op(*self._decode_operands())
        return hyper_input + zero.to(hyper_input.dtype)

    def arm_fp4(self) -> bool:
        """QWEN4_EXP_FP4_DENSE: FP4 copies of ``input_mix_weight_down`` / ``_up``
        (per-output-channel f32 scales) for the fused decode mix, whose buckets
        with ``cmp_applies`` rows then run the cmp kernel on them. Prefill and
        other paths keep the BF16 weights."""
        if (
            self._decode_mix_op is None
            or not self.use_mix
            or getattr(self, "_fp4_operands", None) is not None
        ):
            return False
        from .fp4_dense import quant_rows

        down = self.input_mix_weight_down.weight.data
        up = self.input_mix_weight_up.weight.data
        if self._up_transposed:
            up = up.t()
        qd, sd = quant_rows(down)
        qu, su = quant_rows(up)
        for name, t in (("fp4_down", qd), ("fp4_down_s", sd), ("fp4_up", qu), ("fp4_up_s", su)):
            self.register_buffer(name, t, persistent=False)
        self._fp4_operands = (self.fp4_down, self.fp4_down_s, self.fp4_up, self.fp4_up_s)
        from .kernels.vllm_adapter import build_hc_fp4_anchor_op

        # Built here, not on the first traced call (see fp4_dense._op).
        self._fp4_anchor_op = build_hc_fp4_anchor_op(len(self._decode_weights()) == 4)
        self._build_decode_ops(up_transposed=self._up_transposed)
        return True

    def _decode_fused(self, hyper_input) -> bool:
        """TPU_QWEN4_HC_DECODE_FUSED: one Pallas call for <= 512 BF16 rows."""
        if self._decode_mix_op is None or hyper_input.dim() != 2:
            return False
        if not decode_fused_allows(hyper_input.shape[0], self._hcf_max_rows):
            return False
        if decode_token_tile(hyper_input.shape[0]) is None:
            return False
        if self._decode_mix_op is self._tpu_decode_mix_op:
            if self.prefill_full_tile not in ("auto", 0) and self._use_prefill_mix(
                hyper_input
            ):
                return False
            return _same_tpu_bf16(hyper_input, *self._decode_weights())
        return hyper_input.dtype == torch.bfloat16 and all(
            w.dtype == torch.bfloat16 for w in self._decode_weights()
        )

    def _decode_rows(self, tokens: int) -> bool:
        """Whether this module's fused decode path covers ``tokens`` rows."""
        return (
            self._decode_mix_op is not None
            and decode_fused_allows(tokens, self._hcf_max_rows)
            and decode_token_tile(tokens) is not None
        )

    def decode_fold_rows(self, tokens: int, dtype) -> bool:
        """Whether a deferred combine handed to this HC runs the fused decode mix."""
        return (
            self._decode_combine_mix_op is not None
            and self._decode_rows(tokens)
            and dtype == torch.bfloat16
            and all(w.dtype == torch.bfloat16 for w in self._decode_weights())
        )

    def _hcx_xla(self, hyper_input) -> bool:
        """VLLM_TPU_HC_XLA_MAX_ROWS: skip prefill-tile Pallas ops for <= N rows."""
        has_tiles = (
            self._prefill_norm_op is not None
            or self._prefill_up_op is not None
            or bool(self._prefill_full_ops)
            or self._prefill_inj_mix_op is not None
            or self._prefill_combine_op is not None
        )
        return (
            self._hcx_max_rows > 0
            and has_tiles
            and hyper_input.dim() == 2
            and decode_xla_applies(hyper_input.shape[0], self._hcx_max_rows)
        )

    def _use_prefill_mix(self, hyper_input):
        extra = (
            (self.block_inject_weight.weight,)
            if getattr(self, "_prefill_inject", False)
            else ()
        )
        return (
            self.use_mix
            and bool(self._prefill_full_ops)
            and hyper_input.ndim == 2
            and (
                self.prefill_full_tile != "auto"
                or hyper_input.shape[0] >= AUTO_MIN_TOKENS
            )
            and _same_tpu_bf16(
                hyper_input,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                *extra,
            )
            and _full_tile(self, hyper_input.shape[0], self._prefill_full_ops)
            is not None
        )

    def _residual(self, hyper_input, norm):
        """``mix``'s residual for ``combine``, with the injection gate computed
        here as the fused decode mix computes it.

        This keeps ``block_inject_weight``'s first use inside ``mix`` on every
        path. Piecewise compilation orders a subgraph's inputs by first use, so
        a fused decode bucket and an unfused/prefill bucket of the same model
        then take the same inputs in the same order; the shape-variant hand-over
        refuses a bucket whose inputs moved.
        """
        if not self.use_combine or not hasattr(self, "block_inject_weight"):
            return hyper_input, norm
        injection = F.linear(norm, self.block_inject_weight.weight)
        return hyper_input, 2.0 * torch.sigmoid(injection.float() / self.hc_count)

    def _prefill_weights(self):
        weights = (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            # VLLM_TPU_HC_PREFILL_UP_T transposes inside the op.
            self.input_mix_weight_up.weight,
        )
        if getattr(self, "_prefill_inject", False):
            weights += (self.block_inject_weight.weight,)
        return weights

    def _prefill_residual(self, hyper_input, second):
        """``mix``'s residual pair from a full-mix kernel's second output."""
        if getattr(self, "_prefill_inject", False):
            # The kernel's BF16 gate projection; the gate as ``_residual``.
            return hyper_input, 2.0 * torch.sigmoid(second.float() / self.hc_count)
        return self._residual(hyper_input, second)

    def _prefill_fused_mix(self, hyper_input) -> bool:
        """TPU_QWEN4_HC_PREFILL_FUSED_MIX / ..._COMPARE: fused prefill mix+inject."""
        if (
            self._prefill_inj_mix_op is None
            or not isinstance(self.prefill_full_tile, int)
            or not self.prefill_full_tile
            or hyper_input.ndim != 2
        ):
            return False
        rows = hyper_input.shape[0]
        tile = self.prefill_full_tile
        if rows < 2 * tile:
            return False
        if self._prefill_partial:
            if rows % 32 != 0:
                return False
        elif rows % self._prefill_tile_step != 0:
            return False
        return _same_tpu_bf16(hyper_input, *self._decode_weights())

    def mix(self, hyper_input, small_rows=False):
        """Returns ``mixed, (hyper_input, injection)``: the combine's [T, hc] FP32
        injection gate, computed from the normalized input (``normed`` in its
        place for a hyper-connection without a combine); ``combine`` accepts
        either form.

        ``small_rows``: the rows are megakernel verify tokens (the segment and
        whole-step programs' stock mixes), so the prefill-tile Pallas ops are
        skipped even when the row count matches a tile (128 = 32 requests x 4
        verify rows); the result is the small-row path the kernel itself
        computes."""
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if not self.use_mix:
            raise RuntimeError("mix was disabled for this hyper-connection")
        if self._decode_fused(hyper_input):
            assert self._decode_mix_op is not None
            out = self._decode_mix_op(hyper_input, *self._decode_operands())
            if self.use_combine and hasattr(self, "block_inject_weight"):
                mixed, injection = out
                return mixed, (hyper_input, injection)
            return out, (hyper_input, None)
        hyper_input = self._fp4_anchor(hyper_input)
        skip_prefill = small_rows or self._hcx_xla(hyper_input)
        if not skip_prefill and self._prefill_fused_mix(hyper_input):
            assert self._prefill_inj_mix_op is not None
            mixed, injection = self._prefill_inj_mix_op(
                hyper_input, *self._decode_weights()
            )
            return mixed, (hyper_input, injection)
        if not skip_prefill and self._use_prefill_mix(hyper_input):
            tile = _full_tile(self, hyper_input.shape[0], self._prefill_full_ops)
            assert tile is not None
            if getattr(self, "_prefill_inject", False):
                mixed, second = self._prefill_full_ops[tile](
                    hyper_input, *self._prefill_weights()
                )
                return mixed, self._prefill_residual(hyper_input, second)
            mixed, norm = self._prefill_full_ops[tile](
                hyper_input,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            return mixed, self._residual(hyper_input, norm)
        norm = self._normalize(hyper_input, skip_prefill)
        gate = F.linear(norm, self.input_mix_weight_down.weight)
        # TorchTPU can lower BF16 SiLU through BF16 logistic/tanh, rounding
        # negative tails to zero. Compute the activation in FP32 and round
        # once, matching NVIDIA hc_silu's BF16 result boundary.
        gate = F.silu(gate.float() / self.hc_count).to(gate.dtype)
        if (
            self._prefill_up_op is not None
            and not skip_prefill
            and gate.shape[0] >= self.prefill_up_tile
            and gate.shape[0] % self.prefill_up_tile == 0
            and gate.dtype == torch.bfloat16
            and norm.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
        ):
            mixed = self._prefill_up_op(gate, norm, self.input_mix_weight_up.weight)
            return mixed, self._residual(hyper_input, norm)
        if getattr(self, "_up_transposed", False):
            gate = torch.matmul(gate, self.input_mix_weight_up.weight)
        else:
            gate = F.linear(gate, self.input_mix_weight_up.weight)
        gate = torch.sigmoid(gate.float())
        # Reduce the HC streams in the flat matmul-output layout. Unflattening
        # to [tokens, hc_count, hidden_size] forces an F32 layout conversion at
        # prefill sizes, while these fixed branch slices fuse into one reduction.
        weighted = gate * norm.float()
        mixed = weighted[..., : self.hidden_size]
        for branch in range(1, self.hc_count):
            start = branch * self.hidden_size
            mixed = mixed + weighted[..., start : start + self.hidden_size]
        mixed = mixed / self.hc_count
        return mixed.to(hyper_input.dtype), self._residual(hyper_input, norm)

    def _injection(self, residuals):
        """The combine's [T, hc] FP32 gate from ``mix``'s residual pair."""
        _, hyper_input_normed = residuals
        if hyper_input_normed.shape[-1] == self.hc_count:
            # mix() already computed the [T, hc] FP32 injection gate.
            return hyper_input_normed
        injection = F.linear(hyper_input_normed, self.block_inject_weight.weight)
        return 2.0 * torch.sigmoid(injection.float() / self.hc_count)

    def _use_prefill_combine(self, block_output, hyper_input, hyper_input_normed):
        # Legacy policy: whole tile pairs (or single/partial tiles when enabled).
        if not self._combine_token_tile:
            return False
        legacy = getattr(self, "_legacy_pairs", False)
        partial = getattr(self, "_prefill_partial", False)
        step = (
            getattr(self, "_prefill_tile_step", 2 * self._combine_token_tile)
            if legacy
            else self._combine_token_tile
        )
        min_rows = 2 * self._combine_token_tile if legacy else self._combine_token_tile
        rows_ok = (
            bool(step)
            and hyper_input.shape[0] >= min_rows
            and (
                hyper_input.shape[0] % 32 == 0
                if partial
                else hyper_input.shape[0] % step == 0
            )
        )
        return (
            self.use_combine
            and self._prefill_combine_op is not None
            and hyper_input.ndim == 2
            and block_output.ndim == 2
            and hyper_input_normed is not None
            and hyper_input_normed.ndim == 2
            and block_output.shape[0] == hyper_input.shape[0]
            and hyper_input_normed.shape[0] == hyper_input.shape[0]
            and (
                self.prefill_combine_tile != "auto"
                or hyper_input.shape[0] >= AUTO_MIN_TOKENS
            )
            and rows_ok
            and _same_tpu_bf16(
                hyper_input,
                block_output,
                self.block_inject_weight.weight,
            )
            and hyper_input_normed.device == hyper_input.device
            and (
                (
                    hyper_input_normed.shape[1] == self.hc_count
                    and hyper_input_normed.dtype == torch.float32
                )
                or (
                    hyper_input_normed.shape[1] == hyper_input.shape[1]
                    and hyper_input_normed.dtype == torch.bfloat16
                )
            )
        )

    def combine(self, block_output, residuals):
        if not self.use_combine:
            raise RuntimeError("combine was disabled for this hyper-connection")
        hyper_input, hyper_input_normed = residuals
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size

        injection = self._injection(residuals)
        if (
            self._prefill_combine_op is not None
            and not self._decode_rows(hyper_input.shape[0])
            and not self._hcx_xla(hyper_input)
            and self._use_prefill_combine(block_output, hyper_input, hyper_input_normed)
        ):
            return self._prefill_combine_op(hyper_input, block_output, injection)
        # Keep each HC branch in the projection-native flat layout. The
        # three-dimensional FP32 broadcast otherwise requires a full-layout
        # copy before the next consumer at prefill sizes.
        residual = hyper_input.float()
        block = block_output.float()
        output = torch.cat(
            [
                residual[
                    ..., branch * self.hidden_size : (branch + 1) * self.hidden_size
                ]
                + block * injection[..., branch : branch + 1]
                for branch in range(self.hc_count)
            ],
            dim=-1,
        )
        return output.to(hyper_input.dtype)

    def combine_mix(
        self,
        block_output,
        residuals,
        next_hc,
        prefill_fused=True,
        prefill_fold=False,
    ):
        """``next_hc.mix(self.combine(block_output, residuals))``.

        After a fused decode mix, this combine runs as the prologue of
        ``next_hc``'s fused mix (one Pallas call; the combined hyper input is
        written once and returned as the next residual). ``prefill_fused``
        allows the fused prefill combine-mix at whole prefill tiles; without
        it those sizes run the separate combine and mix. ``prefill_fold``
        (TPU_QWEN4_HC_PREFILL_FOLD, the mlp -> next attn fold) runs those sizes
        through ``next_hc``'s reread combine-mix instead.
        """
        hyper_input, gate = residuals
        if (
            self.use_combine
            and next_hc._decode_combine_mix_op is not None
            and gate is not None
            and gate.shape[-1] == self.hc_count
            and gate.dtype == torch.float32
            and block_output.dtype == torch.bfloat16
            and next_hc._decode_fused(hyper_input)
        ):
            outs = next_hc._decode_combine_mix_op(
                hyper_input, block_output, gate, *next_hc._decode_operands()
            )
            if next_hc.use_combine and hasattr(next_hc, "block_inject_weight"):
                mixed, injection, combined = outs
                return mixed, (combined, injection)
            mixed, combined = outs
            return mixed, (combined, None)
        # QWEN4_EXP_FP4_DENSE: next_hc's operands lifted here as the fused
        # combine-mix above lifts them (identity when not armed).
        hyper_input = next_hc._fp4_anchor(hyper_input)
        residuals = (hyper_input, gate)
        prefill_op = (
            getattr(next_hc, "_prefill_fold_mix_op", None)
            if prefill_fold
            else (
                getattr(next_hc, "_prefill_combine_mix_op", None)
                if prefill_fused
                else None
            )
        )
        if (
            prefill_op is not None
            and self.use_combine
            and gate is not None
            and gate.shape[-1] == self.hc_count
            and gate.dtype == torch.float32
            and block_output.dtype == torch.bfloat16
            and not next_hc._hcx_xla(hyper_input)
            and next_hc._prefill_fused_mix(hyper_input)
        ):
            mixed, injection, combined = prefill_op(
                hyper_input, block_output, gate, *next_hc._decode_weights()
            )
            return mixed, (combined, injection)
        if (
            prefill_fused
            and self.use_combine
            and getattr(next_hc, "_prefill_combine_full_ops", None)
            and self._prefill_combine_op is not None
            and not next_hc._hcx_xla(hyper_input)
            and next_hc._use_prefill_mix(hyper_input)
            and self._use_prefill_combine(block_output, hyper_input, gate)
        ):
            tile = _full_tile(
                next_hc, hyper_input.shape[0], next_hc._prefill_combine_full_ops
            )
            if tile is not None:
                mixed, second, combined = next_hc._prefill_combine_full_ops[tile](
                    hyper_input,
                    block_output,
                    self._injection(residuals),
                    *next_hc._prefill_weights(),
                )
                return mixed, next_hc._prefill_residual(combined, second)
        return next_hc.mix(self.combine(block_output, residuals))


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
    "legacy_prefill_policy",
    "prefill_full_variant",
    "sparse_core_all_gather_offload",
]
