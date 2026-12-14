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
"""Dequantize a per-tensor FP8 `kv_b_proj` before upstream splits it (see
README.md).

Copied from `vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py`'s
`VllmTPUMLAAttention.process_weights_after_loading` at 498a0df735 (BASE);
changes: dequantize a per-tensor FP8 `kv_b_proj` to [n_out, n_in] before the
base class reads it raw, then restore the quantized weight and quant_method
(Mistral-Small-4-119B-2603, the first per-tensor FP8 MLA checkpoint on TPU).
Upstream's own per-tensor branch would transpose it once more, assuming the
CUDA method's [n_in, n_out] storage; the TPU method requantizes it per output
channel and states the scale granularity in [n_out, n_in] terms. The flip-undo
and the dequant must run in this order (flip-undo first) since the stored
scale's granularity is relative to the un-flipped layout; wrapping the base
method from outside, instead of copying it, would reorder them. `super()` is
replaced with an explicit base-class call since this function is assigned
onto the class after definition, outside the class body, so it has no
`__class__` cell for the zero-arg form. `install()` routes only
Mistral-Small-4 to this copy (`patch.py`); every other architecture keeps the
unmodified shared method.
"""

from typing import cast

import torch
from torch.nn import Parameter
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import scaled_dequantize

from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackendImpl
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.configs import should_quantize_on_load
from vllm_torchtpu.layers.core.quantization import quantize_tensor
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors


def _process_weights_after_loading_with_dequant(self: VllmTPUMLAAttention) -> None:
    # Upstream `MLAAttention.process_weights_after_loading` reads this
    # weight raw -- `get_and_maybe_dequant_weights(kv_b_proj).T` -- and
    # asserts the [n_out, n_in] shape. The TPU linear method has already
    # flipped it to (k, n), so present the layout upstream expects for the
    # duration of that call. `kv_b_proj`'s parameters are cleared a few
    # lines below once `W_UK_T`/`W_UV` are extracted, and it never runs a
    # forward pass, so this view is the only consumer either way.
    flipped = getattr(self.kv_b_proj, WEIGHT_FLIPPED_ATTR, False)
    kv_b_weight = None
    if flipped:
        kv_b_weight = cast(Parameter, self.kv_b_proj.weight)
        self.kv_b_proj.weight = Parameter(
            kv_b_weight.transpose(0, 1).contiguous(), requires_grad=False
        )
    # Upstream dequantizes a per-tensor FP8 checkpoint's weight and then
    # transposes it, assuming the CUDA method's [n_in, n_out] storage. The
    # TPU method requantizes it per output channel and states the scale
    # granularity in [n_out, n_in] terms (`weight_block_size`), so hand
    # upstream the dequantized [n_out, n_in] weight as an unquantized one.
    kv_b_quant_method = getattr(self.kv_b_proj, "quant_method", None)
    dequantize = (
        isinstance(kv_b_quant_method, Fp8LinearMethod)
        and not cast(Fp8LinearMethod, kv_b_quant_method).block_quant
    )
    if dequantize:
        if kv_b_weight is None:
            kv_b_weight = cast(Parameter, self.kv_b_proj.weight)
        self.kv_b_proj.weight = Parameter(
            scaled_dequantize(
                self.kv_b_proj.weight,
                self.kv_b_proj.weight_scale,
                group_shape=self.kv_b_proj.weight_block_size,
            ),
            requires_grad=False,
        )
        self.kv_b_proj.quant_method = UnquantizedLinearMethod()
    # Upstream would gather W_UK_T across DCP too; _gather_dcp_qrep_weights
    # does it once, on device.
    dcp_q_replicate, self.dcp_q_replicate = self.dcp_q_replicate, False
    try:
        # `super()` needs a `__class__` cell that only a method defined
        # inside the class body gets; call the base class explicitly.
        MLAAttention.process_weights_after_loading(self)
    finally:
        self.dcp_q_replicate = dcp_q_replicate
        if kv_b_weight is not None:
            self.kv_b_proj.weight = kv_b_weight
        if dequantize:
            self.kv_b_proj.quant_method = kv_b_quant_method

    device = torch.device("tpu")

    if should_quantize_on_load(self.prefix):
        W_UK_T, w_uk_scale = quantize_tensor(
            self.W_UK_T.to(torch.float32), torch.float8_e4m3fn, axis=1
        )
        W_UV, w_uv_scale = quantize_tensor(
            self.W_UV.to(torch.float32), torch.float8_e4m3fn, axis=1
        )
        self.W_UK_T = Parameter(W_UK_T, requires_grad=False)
        self.W_UV = Parameter(W_UV, requires_grad=False)
        self.W_UK_T_scale = Parameter(
            fresh_buffer(w_uk_scale.to(self.act_dtype)).to(device),
            requires_grad=False,
        )
        self.W_UV_scale = Parameter(
            fresh_buffer(w_uv_scale.to(self.act_dtype)).to(device),
            requires_grad=False,
        )

    # move W_UK_T and W_UV into fresh contiguous buffers
    self.W_UK_T = Parameter(fresh_buffer(self.W_UK_T), requires_grad=False)
    self.W_UV = Parameter(fresh_buffer(self.W_UV), requires_grad=False)

    # Keep W_UK_T/W_UV in the activation dtype unless quantized on load via
    # QUANTIZE_ON_LOAD_PREFIXES. There is no quantized bmm for these two, so
    # forward_mla upcasts them back to the activation dtype before torch.bmm
    # anyway; quantizing them on load is strictly a memory-saving technique
    # `kv_cache_quantized_dtype` still governs the KV cache itself.
    self.W_UK_T = Parameter(self.W_UK_T.to(device), requires_grad=False)
    self.W_UV = Parameter(self.W_UV.to(device), requires_grad=False)

    self._gather_dcp_qrep_weights()

    # Safely detach and clear kv_b_proj parameter buffers without breaking
    # PyTorch attribute integrity
    kv_b_proj_params = dict(self.kv_b_proj.named_parameters())
    for key in kv_b_proj_params:
        if key in self.kv_b_proj._parameters:
            self.kv_b_proj._parameters[key] = None
        elif hasattr(self.kv_b_proj, key):
            delattr(self.kv_b_proj, key)

    if self.W_UK_T.device.type == "tpu":
        tensors: list[torch.Tensor] = [self.W_UK_T, self.W_UV]
        if hasattr(self, "W_UK_T_scale"):
            tensors.extend([self.W_UK_T_scale, self.W_UV_scale])
        tensors.extend(
            t
            for t in (self.W_UK_T_dcp_qrep, self.W_UK_T_dcp_qrep_scale)
            if t is not None
        )
        synchronize_tensors(tensors)

    impl = cast(PallasMLAttentionBackendImpl, self.impl)
    q_scale, k_scale, v_scale = impl._get_kv_scales(self)
    self.mla_op = impl._build_mla_op(
        self, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
    )
    self.sparse_mla_op = impl._build_sparse_mla_op(self)

    dcp_size = getattr(impl, "dcp_size", 1)
    self.sparse_mla_dcp_op = None
    if dcp_size > 1:
        self.sparse_mla_dcp_op = impl._build_sparse_mla_dcp_op(
            self, dcp_size, impl.dcp_interleave_size
        )
    self.pcp_write_split_op = None
    self.pcp_prefill_op = None
    if getattr(impl, "pcp_kv_gather", False):
        self.pcp_write_split_op = impl._build_pcp_write_split_op(self)
        self.pcp_prefill_op = impl._build_pcp_prefill_op(self)


def install() -> None:
    """Swap in the dequantizing `process_weights_after_loading`, once.

    `VllmTPUMLAAttention` is the shared MLA attention class for every model;
    this only runs from `patch.py`'s Mistral-Small-4 architecture gate, so
    every other model keeps calling the original method body.
    """
    if (
        VllmTPUMLAAttention.process_weights_after_loading
        is _process_weights_after_loading_with_dequant
    ):
        return
    VllmTPUMLAAttention.process_weights_after_loading = (
        _process_weights_after_loading_with_dequant
    )
