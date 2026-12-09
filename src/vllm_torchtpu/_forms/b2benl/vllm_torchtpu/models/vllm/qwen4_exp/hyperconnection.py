# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-native [token, branch, hidden] HyperConnections.

Reuse the common checkpoint structure with a TPU-specific SiLU precision
boundary; the NVIDIA model owns CUDA kernels and is not imported here.
"""

import torch
import torch.nn.functional as F
from vllm.models.qwen4_exp.common import hyperconnection as common_hc

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.hc_decode import MAX_TOKENS, decode_token_tile
# q38 K5 BEGIN (TPU_QWEN4_HC_DECODE_FP8, default off; kernels/qwen4_exp/hc_decode_fp8.py): read once at import. Unset or
# "0" leaves every path below exactly as before (each K5 block is guarded by this constant False).
import os  # noqa: E402

_Q38_HCF8 = os.environ.get("TPU_QWEN4_HC_DECODE_FP8", "").strip() not in ("", "0")
# q38 K5 END
# q38 K5 BEGIN (U5 helper, refs/roofdec/k5step-v1): called only from the U5 blocks below, each guarded by _Q38_HCF8 and the
# module holding the packs. A packed module's FP8 fused ops take (bf16 HC weights..., hdn, hup, hdn_s, hup_s); without this
# its unfused paths (>= 512 rows, prefill) took the bf16 weights only, so the two traces' piecewise subgraphs differed by 4
# buffer inputs per HC site and the shape-variant hand-over refused the bucket at startup (ShapeSpecializationError,
# compilation/shape_variants.py BucketExecutables.get). Here the unfused result takes the four packs as inputs too, in the
# fused ops' order and after the module's bf16 weights. Exact: t - (+0.0) == t for every t (-0.0 and NaN included);
# zeros_like reads no pack element, so no pack value reaches t, and a constant-zero subtraction folds away in XLA.


def _q38_hcf8_touch(module, t):
    zero = (
        torch.zeros_like(module._q38_hcf8_hdn[:1, :1], dtype=t.dtype)
        + torch.zeros_like(module._q38_hcf8_hup[:1, :1], dtype=t.dtype)
        + torch.zeros_like(module._q38_hcf8_hdn_s[:1, :1], dtype=t.dtype)
        + torch.zeros_like(module._q38_hcf8_hup_s[:1, :1], dtype=t.dtype)
    )
    return t - zero
# q38 K5 END

GroupedGemmaRMSNorm = common_hc.GroupedGemmaRMSNorm
HyperConnectionBase = common_hc.HyperConnectionBase
HyperConnectionConfig = common_hc.HyperConnectionConfig


class GatedResidual(common_hc.GatedResidual):
    """Match NVIDIA HC FP32 elementwise math between BF16 boundaries."""

    def __init__(
        self,
        *args,
        prefill_up_tile: int = 0,
        prefill_norm_tile: int = 0,
        prefill_full_tile: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if prefill_up_tile and (prefill_up_tile < 128 or prefill_up_tile % 128):
            raise ValueError("HC prefill up tile must be a multiple of 128")
        if prefill_norm_tile and (prefill_norm_tile < 64 or prefill_norm_tile % 64):
            raise ValueError("HC prefill norm tile must be a multiple of 64")
        if prefill_full_tile and (prefill_full_tile < 128 or prefill_full_tile % 128):
            raise ValueError("HC prefill full mix tile must be a multiple of 128")
        self.prefill_up_tile = prefill_up_tile
        self.prefill_norm_tile = prefill_norm_tile
        self.prefill_full_tile = prefill_full_tile
        self._prefill_up_op = None
        self._prefill_norm_op = None
        self._prefill_full_op = None
        self._prefill_combine_op = None
        # Fused prefill mix and combine take T % tile == 0 (any count >= 2)
        # under TPU_QWEN4_HC_PREFILL_ODD_TILES or ..._FUSED_MIX, else even
        # tile counts only (the served default).
        self._prefill_tile_step = (
            prefill_full_tile
            if envs.TPU_QWEN4_HC_PREFILL_ODD_TILES
            or envs.TPU_QWEN4_HC_PREFILL_FUSED_MIX
            else 2 * prefill_full_tile
        )
        # TPU_QWEN4_HC_PREFILL_PARTIAL_TILE: any multiple of 32 rows (at least
        # two tiles) runs whole tiles plus one partial last tile.
        self._prefill_partial = bool(
            envs.TPU_QWEN4_HC_PREFILL_PARTIAL_TILE and prefill_full_tile
        )
        partial = self._prefill_partial
        norm_impl = envs.TPU_QWEN4_HC_PREFILL_NORM.lower()
        self._prefill_inj_mix_op = None
        self._prefill_combine_mix_op = None
        # q38 PSTEP-HC L3: the previous layer's mlp combine ahead of this attn
        # mix (TPU_QWEN4_HC_PREFILL_FOLD), with the reread prologue.
        self._prefill_fold_mix_op = None
        # q38 PSTEP-HC L2 (TPU_QWEN4_HC_PREFILL_DOWN_ASM): passed only when set,
        # so the builders' cache keys and op names are unchanged when unset.
        down_asm = {"down_asm": True} if envs.TPU_QWEN4_HC_PREFILL_DOWN_ASM else {}
        if (
            envs.TPU_QWEN4_HC_PREFILL_FUSED_MIX
            and prefill_full_tile
            and self.config.hc_per_branch_norm
            and self.hidden_size % 128 == 0
            and hasattr(self, "input_mix_weight_down")
            and hasattr(self, "block_inject_weight")
        ):
            from vllm_torchtpu.kernels.qwen4_exp.vllm_adapter import (
                build_prefill_combine_mix_op,
                build_prefill_inj_mix_op,
            )

            eps = self.hc_norm.variance_epsilon
            self._prefill_inj_mix_op = build_prefill_inj_mix_op(
                self.hc_count, self.hidden_size, eps, prefill_full_tile, partial, norm_impl,
                **down_asm,
            )
            # Used by the preceding HC's combine_mix (attn -> mlp).
            self._prefill_combine_mix_op = build_prefill_combine_mix_op(
                self.hc_count, self.hidden_size, eps, prefill_full_tile, partial, norm_impl,
                **down_asm,
            )
            if envs.TPU_QWEN4_HC_PREFILL_FOLD:
                # Used by the previous layer's mlp combine_mix (mlp -> attn).
                self._prefill_fold_mix_op = build_prefill_combine_mix_op(
                    self.hc_count,
                    self.hidden_size,
                    eps,
                    prefill_full_tile,
                    partial,
                    norm_impl,
                    reread=True,
                    **down_asm,
                )
        if (
            prefill_full_tile
            and self.hidden_size % 128 == 0
            and hasattr(self, "block_inject_weight")
        ):
            from vllm_torchtpu.kernels.qwen4_exp.vllm_adapter import (
                build_gated_residual_op,
            )

            self._prefill_combine_op = build_gated_residual_op(
                self.hc_count, self.hidden_size, prefill_full_tile, partial
            )
        if (
            prefill_full_tile
            and self.config.hc_per_branch_norm
            and hasattr(self, "input_mix_weight_down")
        ):
            from vllm_torchtpu.kernels.qwen4_exp.vllm_adapter import build_full_mix_op

            self._prefill_full_op = build_full_mix_op(
                self.hc_count,
                self.hidden_size,
                self.hc_norm.variance_epsilon,
                prefill_full_tile,
                partial,
                norm_impl,
            )
        if prefill_norm_tile and self.config.hc_per_branch_norm:
            from vllm_torchtpu.kernels.qwen4_exp.vllm_adapter import build_norm_op

            self._prefill_norm_op = build_norm_op(
                self.hc_count,
                self.hidden_size,
                self.hc_norm.variance_epsilon,
                prefill_norm_tile,
            )
        self._decode_mix_op = None
        self._decode_combine_mix_op = None
        if (
            envs.TPU_QWEN4_HC_DECODE_FUSED
            and self.config.hc_per_branch_norm
            and self.hidden_size % 128 == 0
            and hasattr(self, "input_mix_weight_down")
        ):
            from vllm_torchtpu.kernels.qwen4_exp.vllm_adapter import (
                build_decode_combine_mix_op,
                build_decode_mix_op,
            )

            inject = hasattr(self, "block_inject_weight")
            eps = self.hc_norm.variance_epsilon
            self._decode_mix_op = build_decode_mix_op(
                self.hc_count, self.hidden_size, eps, inject
            )
            if inject or envs.TPU_QWEN4_HC_DECODE_FOLD:
                # Used by the preceding HC's combine_mix: attn -> mlp, and
                # with TPU_QWEN4_HC_DECODE_FOLD mlp -> next attn and mlp ->
                # the final mixer (no injection gate).
                self._decode_combine_mix_op = build_decode_combine_mix_op(
                    self.hc_count, self.hidden_size, eps, inject
                )
        # q38 K5 BEGIN: the FP8-weight twins of the two fused decode ops above, built only with the key set and the fused
        # decode op present. They run only on a module that holds the FP8 packs (hc_decode_fp8.pack_hc_fp8_weights: the
        # target model only, once after load). Unset, no attribute is added.
        if _Q38_HCF8 and self._decode_mix_op is not None:
            from vllm_torchtpu.kernels.qwen4_exp.hc_decode_fp8 import build_fp8_ops

            self._q38_hcf8_ops = build_fp8_ops(
                self.hc_count,
                self.hidden_size,
                self.hc_norm.variance_epsilon,
                hasattr(self, "block_inject_weight"),
            )
        # q38 K5 END
        if prefill_up_tile and hasattr(self, "input_mix_weight_up"):
            # Register before Dynamo traces forward; registration itself uses
            # Python inspect and cannot execute inside a compiled graph.
            from vllm_torchtpu.kernels.qwen4_exp.vllm_adapter import (
                build_up_epilogue_op,
            )

            self._prefill_up_op = build_up_epilogue_op(
                self.hc_count, self.hidden_size, prefill_up_tile
            )

    def _normalize(self, hyper_input):
        if not self.config.hc_per_branch_norm:
            return super()._normalize(hyper_input)
        if (
            self._prefill_norm_op is not None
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

    def disable_decode_fused(self):
        """Keep the unfused mix at every token count.

        For a module traced once for every token bucket (the MTP draft): the
        fused path is chosen by the token count while tracing, so that one
        graph could not serve buckets on the other side of the choice.
        """
        self._decode_mix_op = None
        self._decode_combine_mix_op = None

    def _decode_weights(self):
        weights = (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        )
        if hasattr(self, "block_inject_weight"):
            weights += (self.block_inject_weight.weight,)
        return weights

    def _decode_fused(self, hyper_input) -> bool:
        """TPU_QWEN4_HC_DECODE_FUSED: one Pallas call for < 512 BF16 rows.

        The cap is exclusive and is tested before ``decode_token_tile``, whose
        own bound is ``<= MAX_TOKENS``: ``combine`` takes the fused prefill
        path at ``tokens >= 2 * prefill_full_tile`` (512 as served), and a
        trace at the 512 bucket that also assumed ``tokens <= 512`` would have
        its token count refined to the constant 512 (see
        compilation/shape_variants.py on half-open token gates).
        """
        return (
            self._decode_mix_op is not None
            and hyper_input.dim() == 2
            and hyper_input.shape[0] < MAX_TOKENS
            and decode_token_tile(hyper_input.shape[0]) is not None
            and hyper_input.dtype == torch.bfloat16
            and all(w.dtype == torch.bfloat16 for w in self._decode_weights())
        )

    def _prefill_full_rows(self, tokens: int) -> bool:
        """Whole fused-prefill tiles: at least two, and an even count unless
        TPU_QWEN4_HC_PREFILL_ODD_TILES / ..._FUSED_MIX allow any count."""
        if self._prefill_partial:
            return tokens >= 2 * self.prefill_full_tile and tokens % 32 == 0
        return (
            tokens >= 2 * self.prefill_full_tile
            and tokens % self._prefill_tile_step == 0
        )

    def _prefill_fused_mix(self, hyper_input) -> bool:
        """TPU_QWEN4_HC_PREFILL_FUSED_MIX: norm, gate, mix and the injection
        gate in one Pallas pass over whole prefill tiles."""
        return (
            self._prefill_inj_mix_op is not None
            and hyper_input.dim() == 2
            and self._prefill_full_rows(hyper_input.shape[0])
            and hyper_input.dtype == torch.bfloat16
            and all(w.dtype == torch.bfloat16 for w in self._decode_weights())
        )

    def _residual(self, hyper_input, norm):
        """``mix``'s residual for ``combine``, with the injection gate computed
        here as the fused decode mix computes it.

        This keeps ``block_inject_weight``'s first use inside ``mix`` on every
        path. Piecewise compilation orders a subgraph's inputs by first use, so
        a fused decode bucket and an unfused bucket of the same model then take
        the same inputs in the same order; the shape-variant hand-over refuses
        a bucket whose inputs moved (h21 j-b1210ac2).
        """
        if not hasattr(self, "block_inject_weight"):
            return hyper_input, norm
        injection = F.linear(norm, self.block_inject_weight.weight)
        return hyper_input, 2.0 * torch.sigmoid(injection.float() / self.hc_count)

    def mix(self, hyper_input):
        """Returns ``mixed, (hyper_input, injection)``: the combine's [T, hc] FP32
        injection gate, computed from the normalized input (``normed`` in its
        place for a hyper-connection without a combine); ``combine`` accepts
        either form."""
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if not hasattr(self, "input_mix_weight_down"):
            raise RuntimeError("mix was disabled for this hyper-connection")
        # q38 K5 BEGIN: the FP8-weight fused decode mix, only on a module holding the packs (key set; target model only).
        if _Q38_HCF8 and hasattr(self, "_q38_hcf8_hdn") and self._decode_fused(hyper_input):
            out = self._q38_hcf8_ops[0](
                hyper_input,
                *self._decode_weights(),
                self._q38_hcf8_hdn,
                self._q38_hcf8_hup,
                self._q38_hcf8_hdn_s,
                self._q38_hcf8_hup_s,
            )
            if hasattr(self, "block_inject_weight"):
                mixed, injection = out
                return mixed, (hyper_input, injection)
            return out, (hyper_input, None)
        # q38 K5 END
        if self._decode_fused(hyper_input):
            out = self._decode_mix_op(hyper_input, *self._decode_weights())
            if hasattr(self, "block_inject_weight"):
                mixed, injection = out
                return mixed, (hyper_input, injection)
            return out, (hyper_input, None)
        if self._prefill_fused_mix(hyper_input):
            mixed, injection = self._prefill_inj_mix_op(
                hyper_input, *self._decode_weights()
            )
            # q38 K5 BEGIN (U5): the packs after the op's bf16 weights, as the FP8 fused op takes them.
            if _Q38_HCF8 and hasattr(self, "_q38_hcf8_hdn"):
                mixed = _q38_hcf8_touch(self, mixed)
            # q38 K5 END
            return mixed, (hyper_input, injection)
        if (
            self._prefill_full_op is not None
            and self._prefill_full_rows(hyper_input.shape[0])
            and hyper_input.dtype == torch.bfloat16
            and self.hc_norm.weight.dtype == torch.bfloat16
            and self.input_mix_weight_down.weight.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
        ):
            mixed, norm = self._prefill_full_op(
                hyper_input,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            # q38 K5 BEGIN (U5): _residual first (block_inject_weight's first use stays ahead of the packs), then the packs.
            if _Q38_HCF8 and hasattr(self, "_q38_hcf8_hdn"):
                residual = self._residual(hyper_input, norm)
                return _q38_hcf8_touch(self, mixed), residual
            # q38 K5 END
            return mixed, self._residual(hyper_input, norm)
        norm = self._normalize(hyper_input)
        gate = F.linear(norm, self.input_mix_weight_down.weight) / self.hc_count
        # TorchTPU can lower BF16 SiLU through BF16 logistic/tanh, rounding
        # negative tails to zero. Compute the activation in FP32 and round
        # once, matching NVIDIA hc_silu's BF16 result boundary.
        gate = F.silu(gate.float()).to(gate.dtype)
        if (
            self._prefill_up_op is not None
            and gate.shape[0] >= self.prefill_up_tile
            and gate.shape[0] % self.prefill_up_tile == 0
            and gate.dtype == torch.bfloat16
            and norm.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
        ):
            mixed = self._prefill_up_op(gate, norm, self.input_mix_weight_up.weight)
            # q38 K5 BEGIN (U5): _residual first (block_inject_weight's first use stays ahead of the packs), then the packs.
            if _Q38_HCF8 and hasattr(self, "_q38_hcf8_hdn"):
                residual = self._residual(hyper_input, norm)
                return _q38_hcf8_touch(self, mixed), residual
            # q38 K5 END
            return mixed, self._residual(hyper_input, norm)
        gate = F.linear(gate, self.input_mix_weight_up.weight)
        gate = torch.sigmoid(gate.float()).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        # Reduce the HC streams in the flat matmul-output layout. Unflattening
        # to [tokens, hc_count, hidden_size] forces an F32 layout conversion at
        # prefill sizes, while these fixed branch slices fuse into one reduction.
        weighted = gate.flatten(-2) * norm.float()
        mixed = weighted[..., : self.hidden_size]
        for branch in range(1, self.hc_count):
            start = branch * self.hidden_size
            mixed = mixed + weighted[..., start : start + self.hidden_size]
        mixed = mixed / self.hc_count
        # q38 K5 BEGIN (U5): _residual first (block_inject_weight's first use stays ahead of the packs), then the packs.
        if _Q38_HCF8 and hasattr(self, "_q38_hcf8_hdn"):
            residual = self._residual(hyper_input, norm)
            return _q38_hcf8_touch(self, mixed.to(hyper_input.dtype)), residual
        # q38 K5 END
        return mixed.to(hyper_input.dtype), self._residual(hyper_input, norm)

    def combine(self, block_output, residuals):
        if not hasattr(self, "block_inject_weight"):
            raise RuntimeError("combine was disabled for this hyper-connection")
        hyper_input, hyper_input_normed = residuals
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size

        if hyper_input_normed.shape[-1] == self.hc_count:
            # The fused decode mix already produced the injection gate.
            injection = hyper_input_normed
        else:
            injection = F.linear(hyper_input_normed, self.block_inject_weight.weight)
            injection = 2.0 * torch.sigmoid(injection.float() / self.hc_count)
        if (
            self._prefill_combine_op is not None
            and self._prefill_full_rows(hyper_input.shape[0])
            and hyper_input.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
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
        self, block_output, residuals, next_hc, prefill_fused=True, prefill_fold=False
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
        # q38 K5 BEGIN: the FP8-weight fused combine + mix, only when next_hc holds the packs (key set; target model only).
        if (
            _Q38_HCF8
            and hasattr(next_hc, "_q38_hcf8_hdn")
            and next_hc._q38_hcf8_ops[1] is not None
            and gate is not None
            and gate.shape[-1] == self.hc_count
            and gate.dtype == torch.float32
            and block_output.dtype == torch.bfloat16
            and next_hc._decode_fused(hyper_input)
        ):
            outs = next_hc._q38_hcf8_ops[1](
                hyper_input,
                block_output,
                gate,
                *next_hc._decode_weights(),
                next_hc._q38_hcf8_hdn,
                next_hc._q38_hcf8_hup,
                next_hc._q38_hcf8_hdn_s,
                next_hc._q38_hcf8_hup_s,
            )
            if hasattr(next_hc, "block_inject_weight"):
                mixed, injection, combined = outs
                return mixed, (combined, injection)
            mixed, combined = outs
            return mixed, (combined, None)
        # q38 K5 END
        if (
            next_hc._decode_combine_mix_op is not None
            and gate is not None
            and gate.shape[-1] == self.hc_count
            and gate.dtype == torch.float32
            and block_output.dtype == torch.bfloat16
            and next_hc._decode_fused(hyper_input)
        ):
            outs = next_hc._decode_combine_mix_op(
                hyper_input, block_output, gate, *next_hc._decode_weights()
            )
            if hasattr(next_hc, "block_inject_weight"):
                mixed, injection, combined = outs
                return mixed, (combined, injection)
            mixed, combined = outs
            return mixed, (combined, None)
        fold_op = getattr(next_hc, "_prefill_fold_mix_op", None) if prefill_fold else None
        if (
            fold_op is not None
            and gate is not None
            and gate.shape[-1] == self.hc_count
            and gate.dtype == torch.float32
            and block_output.dtype == torch.bfloat16
            and next_hc._prefill_fused_mix(hyper_input)
        ):
            mixed, injection, combined = fold_op(
                hyper_input, block_output, gate, *next_hc._decode_weights()
            )
            # q38 K5 BEGIN (U5): next_hc's packs after the op's bf16 weights, as the FP8 fused combine op takes them.
            if _Q38_HCF8 and hasattr(next_hc, "_q38_hcf8_hdn"):
                mixed = _q38_hcf8_touch(next_hc, mixed)
            # q38 K5 END
            return mixed, (combined, injection)
        if (
            prefill_fused
            and next_hc._prefill_combine_mix_op is not None
            and gate is not None
            and gate.shape[-1] == self.hc_count
            and gate.dtype == torch.float32
            and block_output.dtype == torch.bfloat16
            and next_hc._prefill_fused_mix(hyper_input)
        ):
            mixed, injection, combined = next_hc._prefill_combine_mix_op(
                hyper_input, block_output, gate, *next_hc._decode_weights()
            )
            # q38 K5 BEGIN (U5): next_hc's packs after the op's bf16 weights, as the FP8 fused combine op takes them.
            if _Q38_HCF8 and hasattr(next_hc, "_q38_hcf8_hdn"):
                mixed = _q38_hcf8_touch(next_hc, mixed)
            # q38 K5 END
            return mixed, (combined, injection)
        return next_hc.mix(self.combine(block_output, residuals))


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
]
