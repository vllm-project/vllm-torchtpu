# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU unit tests for Wave 18A prefill GDN + Shared MoE load-time FP8.

Covers:
1. Default-OFF registration of VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8 in envs.py & protected files.
2. Qwen4ExpDecoderLayer wiring (off-path untouched, on-path quantizes all 6 GDN + Shared MoE
   projections while keeping in_proj_ba, shared_expert_gate, and mlp.gate BF16; PCP > 1 skips
   GDN projections; non-FP8 chips stay BF16).
3. verify_shared_expert_replica passes pre-process_weights_after_loading, and post-load FP8
   weights/scales of shared_expert match the TP rank's slice of shared_expert_local bit-for-bit.
4. End-to-end W8A16 (<=64) & W8A8 (>64) accuracy (cos_sim > 0.999) across all 6 projections
   including KEEP_VLLM_LAYOUT_ATTR=True on in_proj_qkvz.
5. Megakernel weight packer compatibility: kn(), kn_fp8(), _lin_in(), _lin_in_fp8(), _shared(),
   _shared_fp8() handle load-FP8 GDN & Shared MoE (including [k, n] without WEIGHT_FLIPPED_ATTR
   and isr zero-padding) with 0-ULP FP8 reuse and exact BF16 parity.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vllm_torchtpu import envs  # noqa: E402


@contextmanager
def _temp_env(**updates: str | None):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _sim_fp8_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Bit-accurate float8_e4m3fn (1-4-3, bias=7, max=448, no inf) round-to-nearest-even."""
    xf = np.asarray(x, dtype=np.float32)
    sign = np.sign(xf)
    ax = np.minimum(np.abs(xf), np.float32(448.0))
    sub_step = np.float32(2.0 ** -9)
    sub_val = np.rint(ax / sub_step) * sub_step
    safe = np.maximum(ax, np.float32(2.0 ** -6))
    exp = np.floor(np.log2(safe))
    step = np.ldexp(np.float32(1.0), exp.astype(np.int32) - 3)
    norm_val = np.rint(ax / step) * step
    out = np.where(ax < np.float32(2.0 ** -6), sub_val, norm_val)
    return (sign * np.minimum(out, np.float32(448.0))).astype(np.float32)


def _sim_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


class _Fp8Arr:
    """Minimal JAX array stand-in preserving logical BF16/FP8/F32 dtypes."""

    def __init__(self, arr: np.ndarray, dtype: str = "f32"):
        self._a = np.asarray(arr, dtype=np.float32)
        self.dtype = dtype

    @property
    def shape(self):
        return self._a.shape

    def astype(self, dt):
        if dt == "fp8":
            return _Fp8Arr(_sim_fp8_e4m3fn(self._a), "fp8")
        if dt == "bf16":
            return _Fp8Arr(_sim_bf16(self._a), "bf16")
        return _Fp8Arr(self._a.astype(np.float32), dt)

    def __getitem__(self, idx):
        return _Fp8Arr(self._a[idx], self.dtype)

    def __mul__(self, other):
        ov = other._a if isinstance(other, _Fp8Arr) else other
        return _Fp8Arr(self._a * ov, "f32")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        ov = other._a if isinstance(other, _Fp8Arr) else other
        return _Fp8Arr(self._a / ov, "f32")

    def __rtruediv__(self, other):
        ov = other._a if isinstance(other, _Fp8Arr) else other
        return _Fp8Arr(ov / self._a, "f32")


class _Dev:
    def __init__(self, t: str = "cpu"):
        self.type = t


class _MiniTensor:
    """Lightweight torch.Tensor stand-in supporting BF16/FP8/F32 ops, narrow, pad, stack, cat."""

    def __init__(self, arr: np.ndarray, dtype: str = "bf16", device=None):
        self._a = np.asarray(arr, dtype=np.float32).copy()
        self.dtype = dtype
        self.device = device or _Dev("cpu")

    @property
    def data(self):
        return self

    @data.setter
    def data(self, v):
        self._a = v._a.copy()
        self.dtype = v.dtype

    @property
    def shape(self):
        return self._a.shape

    def dim(self) -> int:
        return self._a.ndim

    def numel(self) -> int:
        return int(self._a.size)

    def to(self, dtype):
        if dtype == "fp8":
            return _MiniTensor(_sim_fp8_e4m3fn(self._a), "fp8", self.device)
        if dtype == "bf16":
            return _MiniTensor(_sim_bf16(self._a), "bf16", self.device)
        return _MiniTensor(self._a.astype(np.float32), dtype, self.device)

    def float(self):
        return self.to("f32")

    def abs(self):
        return _MiniTensor(np.abs(self._a), self.dtype, self.device)

    def amax(self, dim=None, keepdim=False):
        return _MiniTensor(np.max(self._a, axis=dim, keepdims=keepdim), self.dtype, self.device)

    def clamp(self, min=None, max=None):
        lo = -np.inf if min is None else min
        hi = np.inf if max is None else max
        return _MiniTensor(np.clip(self._a, lo, hi), self.dtype, self.device)

    def t(self):
        return _MiniTensor(self._a.T, self.dtype, self.device)

    def transpose(self, d0: int, d1: int):
        axes = list(range(self._a.ndim))
        axes[d0], axes[d1] = axes[d1], axes[d0]
        return _MiniTensor(np.transpose(self._a, axes), self.dtype, self.device)

    def contiguous(self):
        return _MiniTensor(np.ascontiguousarray(self._a), self.dtype, self.device)

    def reshape(self, *s):
        if len(s) == 1 and isinstance(s[0], (tuple, list)):
            s = tuple(s[0])
        return _MiniTensor(self._a.reshape(*s), self.dtype, self.device)

    def unsqueeze(self, dim: int):
        return _MiniTensor(np.expand_dims(self._a, axis=dim), self.dtype, self.device)

    def narrow(self, dim: int, start: int, length: int):
        sl = [slice(None)] * self._a.ndim
        sl[dim] = slice(start, start + length)
        return _MiniTensor(self._a[tuple(sl)], self.dtype, self.device)

    def __getitem__(self, idx):
        return _MiniTensor(self._a[idx], self.dtype, self.device)

    def __setitem__(self, idx, val):
        v = val._a if isinstance(val, _MiniTensor) else np.asarray(val, dtype=np.float32)
        self._a[idx] = v

    def __truediv__(self, other):
        ov = other._a if isinstance(other, _MiniTensor) else other
        return _MiniTensor(self._a / ov, "f32", self.device)

    def __mul__(self, other):
        ov = other._a if isinstance(other, _MiniTensor) else other
        return _MiniTensor(self._a * ov, "f32", self.device)

    def __add__(self, other):
        ov = other._a if isinstance(other, _MiniTensor) else other
        return _MiniTensor(self._a + ov, self.dtype, self.device)

    def __gt__(self, other):
        ov = other._a if isinstance(other, _MiniTensor) else other
        return self._a > ov


@contextmanager
def _wave18_stubs(*, chip: str = "tpu_7x", pcp_size: int = 1, tp_rank: int = 0, tp_size: int = 4):
    """Install lightweight torch/jax/vllm stubs to import real quant.py, model.py, qwen38_weights.py."""
    saved: dict[str, types.ModuleType | None] = {}
    mods: dict[str, types.ModuleType] = {}

    def pkg(name: str, real_path: list[str] | None = None) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = list(real_path) if real_path is not None else []
        mods[name] = m
        return m

    def mod(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        mods[name] = m
        return m

    class _Module:
        def __init__(self):
            pass

    class _LinearBase(_Module):
        def __init__(self, n_out: int, n_in: int, prefix: str = "", quant_method=None):
            super().__init__()
            self.prefix = prefix
            self.quant_method = quant_method if quant_method is not None else _Unquantized()
            self.weight = _MiniTensor(np.zeros((n_out, n_in), dtype=np.float32), "bf16")
            self.reduce_results = True

    class _LinearMethodBase:
        pass

    class _Unquantized(_LinearMethodBase):
        def create_weights(self, layer, input_size_per_partition, output_partition_sizes, *_a, **_k):
            layer.weight = _MiniTensor(
                np.zeros((sum(output_partition_sizes), input_size_per_partition), np.float32),
                "bf16",
            )

    # torch + torch.nn + torch.nn.functional
    torch_m = pkg("torch")
    torch_m.Tensor = _MiniTensor
    torch_m.float8_e4m3fn = "fp8"
    torch_m.bfloat16 = "bf16"
    torch_m.float32 = "f32"
    torch_m.int32 = "i32"
    torch_m.uint8 = "u8"
    torch_m.dtype = object
    torch_m.device = _Dev
    torch_m.zeros = lambda shape, dtype="bf16", device=None: _MiniTensor(np.zeros(shape, np.float32), dtype, device)
    torch_m.ones = lambda shape, dtype="f32", device=None: _MiniTensor(np.ones(shape, np.float32), dtype, device)
    torch_m.ones_like = lambda t: _MiniTensor(np.ones_like(t._a), t.dtype, t.device)
    torch_m.where = lambda cond, x, y: _MiniTensor(
        np.where(cond._a if isinstance(cond, _MiniTensor) else cond, x._a, y._a), x.dtype, x.device
    )
    torch_m.cat = lambda ts, dim=0: _MiniTensor(
        np.concatenate([t._a for t in ts], axis=dim), ts[0].dtype, ts[0].device
    )
    torch_m.stack = lambda ts, dim=0: _MiniTensor(
        np.stack([t._a for t in ts], axis=dim), ts[0].dtype, ts[0].device
    )
    torch_m.equal = lambda a, b: bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a._a, b._a))

    nn_m = pkg("torch.nn")
    nn_m.Module = _Module
    nn_m.ModuleList = list
    nn_m.Parameter = lambda t, requires_grad=False: t
    torch_m.nn = nn_m

    fn_m = mod("torch.nn.functional")

    def _f_pad(t: _MiniTensor, pad: tuple[int, ...], value: float = 0.0):
        # PyTorch pad order: (last_left, last_right, second_last_left, second_last_right, ...)
        np_pad = [(0, 0)] * t._a.ndim
        for i in range(0, len(pad), 2):
            axis = t._a.ndim - 1 - (i // 2)
            np_pad[axis] = (pad[i], pad[i + 1])
        return _MiniTensor(np.pad(t._a, np_pad, constant_values=value), t.dtype, t.device)

    fn_m.pad = _f_pad
    nn_m.functional = fn_m

    # jax + pallas
    jax_m = pkg("jax")
    jnp_m = mod("jax.numpy")
    jnp_m.float8_e4m3fn = "fp8"
    jnp_m.bfloat16 = "bf16"
    jnp_m.float32 = "f32"
    jnp_m.int32 = "i32"
    jnp_m.uint8 = "u8"
    jnp_m.finfo = lambda dt: (
        SimpleNamespace(max=448.0, tiny=float(np.finfo(np.float32).tiny))
        if dt == "fp8"
        else np.finfo(np.float32)
    )
    jnp_m.abs = lambda x: _Fp8Arr(np.abs(x._a), x.dtype)
    jnp_m.max = lambda x, axis=None, keepdims=False: _Fp8Arr(
        np.max(x._a, axis=axis, keepdims=keepdims), x.dtype
    )
    jnp_m.maximum = lambda x, y: _Fp8Arr(
        np.maximum(x._a if isinstance(x, _Fp8Arr) else x, y._a if isinstance(y, _Fp8Arr) else y),
        "f32",
    )
    jnp_m.clip = lambda x, lo, hi: _Fp8Arr(np.clip(x._a, lo, hi), x.dtype)
    jnp_m.dtype = lambda dt: SimpleNamespace(itemsize={"fp8": 1, "u8": 1, "bf16": 2, "f32": 4, "i32": 4}.get(dt, 4))
    jax_m.numpy = jnp_m

    lax_m = mod("jax.lax")
    lax_m.dot_general = lambda lhs, rhs, dims, preferred_element_type=None: _Fp8Arr(
        lhs._a @ rhs._a, "f32"
    )
    lax_m.DotDimensionNumbers = object
    jax_m.lax = lax_m
    jax_m.Array = object
    jax_m.ShapeDtypeStruct = lambda *a, **k: SimpleNamespace(args=a, kwargs=k)
    jax_m.tree_util = mod("jax.tree_util")
    jax_m.tree_util.register_pytree_node_class = lambda cls: cls
    jax_m.tree_util.register_dataclass = lambda cls: cls

    exp_m = pkg("jax.experimental")
    pl_m = pkg("jax.experimental.pallas")
    pltpu_m = pkg("jax.experimental.pallas.tpu")
    pltpu_m.ChipVersion = SimpleNamespace(
        TPU_7="tpu_7", TPU_7X="tpu_7x", TPU_8I="tpu_8i", TPU_V5E="tpu_v5e"
    )
    pltpu_m.get_tpu_info = lambda: SimpleNamespace(chip_version=chip)
    pl_m.tpu = pltpu_m
    exp_m.pallas = pl_m
    jax_m.experimental = exp_m

    # torch_tpu pallas.jax_op stub -> directly invokes fp8_linear_jax via _Fp8Arr
    tt_m = pkg("torch_tpu")
    tt_int = pkg("torch_tpu._internal")
    tt_pl = mod("torch_tpu._internal.pallas")

    def _jax_op(_name, fn):
        def _call(x, w_q, w_scale, w8a16_max_rows=0):
            out = fn(
                _Fp8Arr(x._a, x.dtype),
                _Fp8Arr(w_q._a, w_q.dtype),
                _Fp8Arr(w_scale._a, w_scale.dtype),
                w8a16_max_rows,
            )
            return _MiniTensor(out._a, out.dtype, x.device)

        _call.register_fake = lambda _f: None
        return _call

    tt_pl.jax_op = _jax_op
    tt_int.pallas = tt_pl
    tt_m._internal = tt_int

    # vllm stubs
    pkg("vllm")
    v_log = mod("vllm.logger")
    v_log.init_logger = lambda _n: SimpleNamespace(
        info=lambda *a, **k: None, info_once=lambda *a, **k: None, warning=lambda *a, **k: None
    )
    pkg("vllm.compilation")
    v_cb = mod("vllm.compilation.backends")
    v_cb.set_model_tag = lambda *a, **k: (lambda c: c)
    v_cd = mod("vllm.compilation.decorators")
    v_cd.support_torch_compile = lambda *a, **k: (lambda c: c)
    v_dist = mod("vllm.distributed")
    tp_grp = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_size)
    v_dist.get_tp_group = lambda: tp_grp
    v_dist.get_dp_group = lambda: SimpleNamespace(rank_in_group=0, world_size=1)
    v_dist.get_ep_group = lambda: tp_grp
    v_dist.tensor_model_parallel_all_reduce = lambda x: x
    v_fc = mod("vllm.forward_context")
    v_fc.get_forward_context = lambda: SimpleNamespace(attn_metadata={})
    pkg("vllm.model_executor")
    pkg("vllm.model_executor.layers")
    v_lin = mod("vllm.model_executor.layers.linear")
    v_lin.LinearBase = _LinearBase
    v_lin.LinearMethodBase = _LinearMethodBase
    v_lin.UnquantizedLinearMethod = _Unquantized
    v_lp = mod("vllm.model_executor.layers.logits_processor")
    v_lp.LogitsProcessor = object
    pkg("vllm.model_executor.layers.mamba")
    v_mu = mod("vllm.model_executor.layers.mamba.mamba_utils")
    v_mu.MambaStateCopyFuncsByType = object
    v_vpe = mod("vllm.model_executor.layers.vocab_parallel_embedding")
    v_vpe.ParallelLMHead = object
    v_vpe.VocabParallelEmbedding = object
    v_vpe.get_masked_input_and_mask = lambda *a, **k: (None, None)
    pkg("vllm.model_executor.model_loader")
    v_wu = mod("vllm.model_executor.model_loader.weight_utils")
    v_wu.default_weight_loader = lambda p, w: None
    pkg("vllm.model_executor.models")
    v_mi = mod("vllm.model_executor.models.interfaces")
    v_mi.HasInnerState = type("HasInnerState", (), {})
    v_mi.IsHybrid = type("IsHybrid", (), {})
    v_mi.SupportsPP = type("SupportsPP", (), {})

    class _FakeQwen3NextMLP(_Module):
        def __init__(self, hidden_size, intermediate_size, prefix="", disable_tp=False, **_k):
            super().__init__()
            out_inter = intermediate_size if disable_tp else intermediate_size // tp_size
            self.gate_up_proj = _LinearBase(2 * out_inter, hidden_size, prefix=prefix + ".gate_up_proj")
            self.down_proj = _LinearBase(hidden_size, out_inter, prefix=prefix + ".down_proj")

    class _FakeQwen3NextSparseMoeBlock(_Module):
        def __init__(self, vllm_config, prefix=""):
            super().__init__()
            t = vllm_config.model_config.hf_text_config
            self.replicate_shared_expert = False
            self.gate = _LinearBase(t.num_experts, t.hidden_size, prefix=prefix + ".gate")
            self.shared_expert_gate = _LinearBase(1, t.hidden_size, prefix=prefix + ".shared_expert_gate")
            self.shared_expert = _FakeQwen3NextMLP(
                t.hidden_size, t.shared_expert_intermediate_size, prefix=prefix + ".shared_expert", disable_tp=False
            )

    v_q3n = mod("vllm.model_executor.models.qwen3_next")
    v_q3n.Qwen3NextMLP = _FakeQwen3NextMLP
    v_q3n.Qwen3NextSparseMoeBlock = _FakeQwen3NextSparseMoeBlock
    v_mut = mod("vllm.model_executor.models.utils")
    v_mut.AutoWeightsLoader = object
    v_mut.PPMissingLayer = object
    v_mut.WeightsMapper = lambda **k: SimpleNamespace(**k)
    v_mut.is_pp_missing_parameter = lambda *a, **k: False
    v_par = mod("vllm.model_executor.parameter")
    v_par.BasevLLMParameter = object
    v_ut = mod("vllm.model_executor.utils")
    v_ut.replace_parameter = lambda layer, name, val: setattr(layer, name, val)
    v_ut.set_weight_attrs = lambda tensor, attrs: [setattr(tensor, k, v) for k, v in attrs.items()]
    v_seq = mod("vllm.sequence")
    v_seq.IntermediateTensors = object
    pkg("vllm.v1")
    v_kvi = mod("vllm.v1.kv_cache_interface")
    v_kvi.MambaSpec = object

    # vllm_torchtpu internal stubs needed by qwen4_exp/model.py & quant.py
    pkg("vllm_torchtpu.models", [str(SRC / "vllm_torchtpu/models")])
    pkg("vllm_torchtpu.models.vllm", [str(SRC / "vllm_torchtpu/models/vllm")])
    pkg("vllm_torchtpu.models.vllm.qwen4_exp", [str(SRC / "vllm_torchtpu/models/vllm/qwen4_exp")])
    pkg("vllm_torchtpu.models.vllm.qwen4_exp.ops", [str(SRC / "vllm_torchtpu/models/vllm/qwen4_exp/ops")])
    pkg("vllm_torchtpu.layers")
    pkg("vllm_torchtpu.layers.adapter")
    pkg("vllm_torchtpu.layers.adapter.custom_ops")
    pkg("vllm_torchtpu.layers.core")

    vt_lc = mod("vllm_torchtpu.layers.adapter.linear_common")
    vt_lc.KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_layout"
    vt_gdn_op = mod("vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op")
    vt_gdn_op.GdnStepMetadataCache = object
    vt_ru = mod("vllm_torchtpu.layers.adapter.custom_ops.rows_update_op")
    vt_ru.update_rows_ = lambda *a, **k: None
    vt_am = mod("vllm_torchtpu.layers.core.attention_metadata")
    vt_am.AttentionMetadata = object
    vt_am.mamba_ckpt_of = lambda *a, **k: None
    vt_am.mamba_state_of = lambda *a, **k: None
    pkg("vllm_torchtpu.core")
    vt_mtf = mod("vllm_torchtpu.core.mamba_tail_fold")
    vt_mtf.prefill_checkpoint_targets = lambda *a, **k: None
    pkg("vllm_torchtpu.kernels")
    pkg("vllm_torchtpu.kernels.qwen4_exp")
    vt_hcp = mod("vllm_torchtpu.kernels.qwen4_exp.hc_prefill_policy")
    vt_hcp.HcPrefillMode = int
    pkg("vllm_torchtpu.megakernel_runtime")
    vt_iol = mod("vllm_torchtpu.megakernel_runtime.qwen38_io_lean")
    vt_iol.io_lean = lambda *a, **k: None
    vt_comp = mod("vllm_torchtpu.compilation")
    vt_comp.bucket_filter = lambda *a, **k: None
    vt_log = mod("vllm_torchtpu.logger")
    vt_log.init_logger = v_log.init_logger
    vt_mlp = mod("vllm_torchtpu.model_loader_patches")
    vt_mlp.expert_mapping_cache_stats = lambda: {}
    vt_utils = mod("vllm_torchtpu.utils")
    vt_utils.fresh_buffer = lambda t: _MiniTensor(t._a.copy(), t.dtype, t.device)
    vt_utils.synchronize_tensors = lambda _ts: None

    # qwen4_exp sibling stubs for model.py import
    q4_sp = mod("vllm_torchtpu.models.vllm.qwen4_exp.sequence_parallel")
    q4_sp.enabled = lambda world: world > 1
    q4_sp.pcp_world_size = lambda: pcp_size

    q4_cfg = mod("vllm_torchtpu.models.vllm.qwen4_exp.config")
    q4_cfg.gdn_cache_spec = lambda *a, **k: None
    q4_cfg.num_speculative_tokens = lambda *a, **k: 0
    q4_cfg.pd_transfer_enabled = lambda *a, **k: False
    q4_cfg.use_unified_pool = lambda: True

    class _FakeGDN(_Module):
        def __init__(self, t, vllm_config=None, prefix="", **_k):
            super().__init__()
            # Per-rank GDN dimensions mirroring Qwen3.8-Flash / tp_size
            qkvz_out = (2 * t.linear_num_key_heads * t.linear_key_head_dim + 2 * t.linear_num_value_heads * t.linear_value_head_dim) // tp_size
            z_dim = (t.linear_num_value_heads * t.linear_value_head_dim) // tp_size
            vh = t.linear_num_value_heads // tp_size
            self.in_proj_qkvz = _LinearBase(qkvz_out, t.hidden_size, prefix=prefix + ".in_proj_qkvz")
            setattr(self.in_proj_qkvz, vt_lc.KEEP_VLLM_LAYOUT_ATTR, True)
            self.in_proj_ba = _LinearBase(2 * vh, t.hidden_size, prefix=prefix + ".in_proj_ba")
            self.out_proj = _LinearBase(t.hidden_size, z_dim, prefix=prefix + ".out_proj")

    q4_gdn = mod("vllm_torchtpu.models.vllm.qwen4_exp.gdn")
    q4_gdn.Qwen4ExpGatedDeltaNetAttention = _FakeGDN

    q4_hc = mod("vllm_torchtpu.models.vllm.qwen4_exp.hyperconnection")
    q4_hc.GatedResidual = lambda *a, **k: SimpleNamespace()
    q4_hc.HyperConnectionConfig = lambda **k: SimpleNamespace(**k)
    q4_ld = mod("vllm_torchtpu.models.vllm.qwen4_exp.layer_digest")
    q4_ld.digest = lambda *a, **k: None
    q4_par = mod("vllm_torchtpu.models.vllm.qwen4_exp.parallel")
    q4_par.PLEParallel = lambda *a, **k: SimpleNamespace()
    q4_pdi = mod("vllm_torchtpu.models.vllm.qwen4_exp.pd_identity")
    q4_pdi.LoadedWeightIdentity = object
    q4_ple = mod("vllm_torchtpu.models.vllm.qwen4_exp.ple")
    q4_ple.PLEInputs = object
    q4_ple.merged_embed_all_reduce = lambda *a, **k: None
    q4_pg = mod("vllm_torchtpu.models.vllm.qwen4_exp.ple_geometry")
    q4_pg.ple_state_shape = lambda *a, **k: ()
    q4_ph = mod("vllm_torchtpu.models.vllm.qwen4_exp.ple_host")
    q4_ph.shared_ple_options = lambda *a, **k: None
    q4_ps = mod("vllm_torchtpu.models.vllm.qwen4_exp.ple_storage")
    q4_ps.SharedPLEOptions = object
    q4_pl = mod("vllm_torchtpu.models.vllm.qwen4_exp.pool_layout")
    q4_pl.POOLED_GDN_CONV_STATE_DTYPE = "bf16"
    q4_pp = mod("vllm_torchtpu.models.vllm.qwen4_exp.pooled_ple")
    q4_pp.Qwen4ExpPooledPLE = lambda *a, **k: SimpleNamespace()
    q4_pip = mod("vllm_torchtpu.models.vllm.qwen4_exp.pp")
    q4_pip.is_first_stage = lambda *a, **k: True
    q4_pip.is_last_stage = lambda *a, **k: True
    q4_pip.pipeline_size = lambda *a, **k: 1
    q4_pip.stage_layers = lambda *a, **k: range(0)
    q4_qsa = mod("vllm_torchtpu.models.vllm.qwen4_exp.qsa")
    q4_qsa.QSAMetadata = object
    q4_qsa.Qwen4ExpQSA = lambda **k: SimpleNamespace(prefix=k.get("prefix", ""))

    # Clear cached real modules so they import cleanly with these stubs.
    to_clear = [
        "vllm_torchtpu.models.vllm.qwen4_exp.ops.fp8_linear",
        "vllm_torchtpu.models.vllm.qwen4_exp.quant",
        "vllm_torchtpu.models.vllm.qwen4_exp.model",
        "vllm_torchtpu.megakernel_runtime.qwen38_weights",
        "vllm_torchtpu.megakernel_runtime.weight_collector",
    ]
    for name in list(mods) + to_clear:
        saved[name] = sys.modules.get(name)
    for name in to_clear:
        sys.modules.pop(name, None)
    sys.modules.update(mods)
    try:
        yield {
            "Unquantized": _Unquantized,
            "LinearBase": _LinearBase,
            "KEEP_VLLM_LAYOUT_ATTR": vt_lc.KEEP_VLLM_LAYOUT_ATTR,
            "tp_grp": tp_grp,
        }
    finally:
        for name in to_clear:
            sys.modules.pop(name, None)
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def _make_fake_cfg():
    t = SimpleNamespace(
        num_hidden_layers=48,
        ple_layer_ids=[],
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 12,
        hidden_size=256,
        shared_expert_intermediate_size=128,
        hidden_act="silu",
        num_experts=128,
        linear_num_key_heads=4,
        linear_num_value_heads=12,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        hc_count=4,
        hc_lowrank=64,
        rms_norm_eps=1e-6,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=t, max_model_len=4096),
        additional_config={},
        quant_config=None,
        device_config=SimpleNamespace(device=_Dev("cpu")),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


class TestWave18PrefillGdnSharedLoadFp8(unittest.TestCase):
    def test_env_flag_default_off_and_protected_files(self):
        with _temp_env(VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8=None):
            self.assertFalse(envs.VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8)
        with _temp_env(VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8="1"):
            self.assertTrue(envs.VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8)
        env_src = (SRC / "vllm_torchtpu/envs.py").read_text()
        self.assertIn("VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8: bool = False", env_src)
        self.assertIn(
            '"VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8": env_bool("VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8", default=False)',
            env_src,
        )
        changed = set(
            subprocess.check_output(
                ["git", "-C", str(REPO), "diff", "--name-only", "HEAD"],
                text=True,
            ).splitlines()
        )
        for forbidden in (
            "src/vllm_torchtpu/layers/core/candidate_sampling.py",
            "src/vllm_torchtpu/layers/core/rejection_sampler.py",
            "src/vllm_torchtpu/layers/core/attention_metadata.py",
            "src/vllm_torchtpu/offload/raiden_store.py",
        ):
            self.assertNotIn(forbidden, changed, f"Protected file touched: {forbidden}")

    def test_decoder_layer_wiring_off_on_pcp_and_chip_gate(self):
        cfg = _make_fake_cfg()

        # 1. Off-path: flag=0 leaves ALL projections UnquantizedLinearMethod.
        with _temp_env(
            VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8="0",
            QWEN4_EXP_PREFILL_SP_SHARED_LOCAL="1",
            QWEN4_EXP_PREFILL_SP_MOE="1",
        ):
            with _wave18_stubs(chip="tpu_7x", pcp_size=1, tp_rank=0, tp_size=4) as st:
                model_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.model")
                layer = model_mod.Qwen4ExpDecoderLayer(cfg, 0, "model.layers.0")
                for proj in (
                    layer.linear_attn.in_proj_qkvz,
                    layer.linear_attn.in_proj_ba,
                    layer.linear_attn.out_proj,
                    layer.mlp.shared_expert.gate_up_proj,
                    layer.mlp.shared_expert.down_proj,
                    layer.mlp.shared_expert_local.gate_up_proj,
                    layer.mlp.shared_expert_local.down_proj,
                    layer.mlp.shared_expert_gate,
                    layer.mlp.gate,
                ):
                    self.assertIsInstance(proj.quant_method, st["Unquantized"])

        # 2. On-path (TPU_7X, PCP=1): all 6 GDN + Shared MoE projections switched to FP8,
        # while in_proj_ba, shared_expert_gate, and mlp.gate stay BF16.
        with _temp_env(
            VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8="1",
            QWEN4_EXP_PREFILL_SP_SHARED_LOCAL="1",
            QWEN4_EXP_PREFILL_SP_MOE="1",
        ):
            with _wave18_stubs(chip="tpu_7x", pcp_size=1, tp_rank=0, tp_size=4) as st:
                quant_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.quant")
                model_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.model")
                gdn_layer = model_mod.Qwen4ExpDecoderLayer(cfg, 0, "model.layers.0")
                for proj in (
                    gdn_layer.linear_attn.in_proj_qkvz,
                    gdn_layer.linear_attn.out_proj,
                    gdn_layer.mlp.shared_expert.gate_up_proj,
                    gdn_layer.mlp.shared_expert.down_proj,
                    gdn_layer.mlp.shared_expert_local.gate_up_proj,
                    gdn_layer.mlp.shared_expert_local.down_proj,
                ):
                    self.assertIsInstance(proj.quant_method, quant_mod.Qwen4ExpFp8LinearMethod)
                # Numerically sensitive / tiny projections remain BF16!
                for bf16_proj in (
                    gdn_layer.linear_attn.in_proj_ba,
                    gdn_layer.mlp.shared_expert_gate,
                    gdn_layer.mlp.gate,
                ):
                    self.assertIsInstance(bf16_proj.quant_method, st["Unquantized"])
                self.assertTrue(getattr(gdn_layer.linear_attn.in_proj_qkvz, st["KEEP_VLLM_LAYOUT_ATTR"], False))
                self.assertFalse(gdn_layer.linear_attn.out_proj.reduce_results)

                # QSA layer (index 3) also quantizes shared_expert + shared_expert_local.
                qsa_layer = model_mod.Qwen4ExpDecoderLayer(cfg, 3, "model.layers.3")
                for proj in (
                    qsa_layer.mlp.shared_expert.gate_up_proj,
                    qsa_layer.mlp.shared_expert.down_proj,
                    qsa_layer.mlp.shared_expert_local.gate_up_proj,
                    qsa_layer.mlp.shared_expert_local.down_proj,
                ):
                    self.assertIsInstance(proj.quant_method, quant_mod.Qwen4ExpFp8LinearMethod)
                self.assertIsInstance(qsa_layer.mlp.shared_expert_gate.quant_method, st["Unquantized"])

        # 3. PCP > 1: skips GDN projections, still quantizes Shared MoE.
        with _temp_env(
            VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8="1",
            QWEN4_EXP_PREFILL_SP_SHARED_LOCAL="1",
            QWEN4_EXP_PREFILL_SP_MOE="1",
        ):
            with _wave18_stubs(chip="tpu_7x", pcp_size=2, tp_rank=0, tp_size=4) as st:
                quant_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.quant")
                model_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.model")
                pcp_layer = model_mod.Qwen4ExpDecoderLayer(cfg, 0, "model.layers.0")
                self.assertIsInstance(pcp_layer.linear_attn.in_proj_qkvz.quant_method, st["Unquantized"])
                self.assertIsInstance(pcp_layer.linear_attn.out_proj.quant_method, st["Unquantized"])
                self.assertIsInstance(pcp_layer.linear_attn.in_proj_ba.quant_method, st["Unquantized"])
                self.assertIsInstance(
                    pcp_layer.mlp.shared_expert.gate_up_proj.quant_method, quant_mod.Qwen4ExpFp8LinearMethod
                )
                self.assertIsInstance(
                    pcp_layer.mlp.shared_expert_local.down_proj.quant_method, quant_mod.Qwen4ExpFp8LinearMethod
                )

        # 4. Non-FP8 chip (TPU_V5E): stays BF16.
        with _temp_env(
            VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8="1",
            QWEN4_EXP_PREFILL_SP_SHARED_LOCAL="1",
            QWEN4_EXP_PREFILL_SP_MOE="1",
        ):
            with _wave18_stubs(chip="tpu_v5e", pcp_size=1, tp_rank=0, tp_size=4) as st:
                model_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.model")
                v5_layer = model_mod.Qwen4ExpDecoderLayer(cfg, 0, "model.layers.0")
                for proj in (
                    v5_layer.linear_attn.in_proj_qkvz,
                    v5_layer.linear_attn.out_proj,
                    v5_layer.mlp.shared_expert.gate_up_proj,
                    v5_layer.mlp.shared_expert_local.down_proj,
                ):
                    self.assertIsInstance(proj.quant_method, st["Unquantized"])

    def test_verify_shared_expert_replica_and_post_load_quantization(self):
        cfg = _make_fake_cfg()
        rng = np.random.default_rng(1801)
        tp_rank, tp_size = 2, 4
        with _temp_env(
            VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8="1",
            QWEN4_EXP_PREFILL_SP_SHARED_LOCAL="1",
            QWEN4_EXP_PREFILL_SP_MOE="1",
        ):
            with _wave18_stubs(chip="tpu_7x", pcp_size=1, tp_rank=tp_rank, tp_size=tp_size) as st:
                model_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.model")
                layer = model_mod.Qwen4ExpDecoderLayer(cfg, 0, "model.layers.0")
                H = cfg.model_config.hf_text_config.hidden_size
                IS = cfg.model_config.hf_text_config.shared_expert_intermediate_size
                half = IS // tp_size

                full_gate = _sim_bf16(rng.standard_normal((IS, H)).astype(np.float32) * 0.2)
                full_up = _sim_bf16(rng.standard_normal((IS, H)).astype(np.float32) * 0.2)
                full_gu = np.concatenate([full_gate, full_up], axis=0)
                full_dn = _sim_bf16(rng.standard_normal((H, IS)).astype(np.float32) * 0.2)

                sl_gu = np.concatenate(
                    [
                        full_gate[tp_rank * half : (tp_rank + 1) * half],
                        full_up[tp_rank * half : (tp_rank + 1) * half],
                    ],
                    axis=0,
                )
                sl_dn = full_dn[:, tp_rank * half : (tp_rank + 1) * half]

                layer.mlp.shared_expert.gate_up_proj.weight = _MiniTensor(sl_gu, "bf16")
                layer.mlp.shared_expert.down_proj.weight = _MiniTensor(sl_dn, "bf16")
                layer.mlp.shared_expert_local.gate_up_proj.weight = _MiniTensor(full_gu, "bf16")
                layer.mlp.shared_expert_local.down_proj.weight = _MiniTensor(full_dn, "bf16")

                # Must pass before process_weights_after_loading (exact load_weights order).
                model_mod.verify_shared_expert_replica(layer.mlp, st["tp_grp"], "layer0")

                # Now run process_weights_after_loading on all 4 shared_expert projections.
                for se in (layer.mlp.shared_expert, layer.mlp.shared_expert_local):
                    for proj in (se.gate_up_proj, se.down_proj):
                        proj.quant_method.process_weights_after_loading(proj)
                        self.assertEqual(proj.weight.dtype, "fp8")
                        self.assertEqual(proj.weight_scale.dtype, "f32")

                # Per-output-channel FP8 of gate_up_proj slice matches full replica bit-for-bit.
                got_gu = layer.mlp.shared_expert.gate_up_proj.weight._a  # [H, 2*half]
                ref_gu = layer.mlp.shared_expert_local.gate_up_proj.weight._a  # [H, 2*IS]
                np.testing.assert_array_equal(got_gu[:, :half], ref_gu[:, tp_rank * half : (tp_rank + 1) * half])
                np.testing.assert_array_equal(
                    got_gu[:, half:], ref_gu[:, IS + tp_rank * half : IS + (tp_rank + 1) * half]
                )
                got_s = layer.mlp.shared_expert.gate_up_proj.weight_scale._a
                ref_s = layer.mlp.shared_expert_local.gate_up_proj.weight_scale._a
                np.testing.assert_array_equal(got_s[:half], ref_s[tp_rank * half : (tp_rank + 1) * half])
                np.testing.assert_array_equal(
                    got_s[half:], ref_s[IS + tp_rank * half : IS + (tp_rank + 1) * half]
                )

    def test_w8a16_and_w8a8_numerical_accuracy_all_6_projections(self):
        rng = np.random.default_rng(1802)
        # Representative per-rank geometries covering all 6 quantized projections
        # (including KEEP_VLLM_LAYOUT_ATTR=True on in_proj_qkvz).
        cases = [
            ("in_proj_qkvz", 256, 512, True),
            ("out_proj", 384, 256, False),
            ("shared_expert.gate_up_proj", 256, 160, False),
            ("shared_expert.down_proj", 80, 256, False),
            ("shared_expert_local.gate_up_proj", 256, 320, False),
            ("shared_expert_local.down_proj", 160, 256, False),
        ]
        with _wave18_stubs(chip="tpu_7x") as st:
            quant_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.quant")
            for name, k_in, n_out, keep_layout in cases:
                proj = st["LinearBase"](n_out, k_in, prefix=name)
                if keep_layout:
                    setattr(proj, st["KEEP_VLLM_LAYOUT_ATTR"], True)
                self.assertTrue(quant_mod.enable_fp8_projection(proj))
                w_bf16 = _sim_bf16(rng.standard_normal((n_out, k_in)).astype(np.float32) * 0.15)
                proj.weight = _MiniTensor(w_bf16, "bf16")
                proj.quant_method.process_weights_after_loading(proj)
                expected_shape = (n_out, k_in) if keep_layout else (k_in, n_out)
                self.assertEqual(proj.weight.shape, expected_shape, name)
                self.assertEqual(proj.weight.dtype, "fp8", name)
                self.assertEqual(proj.weight_scale.shape, (n_out,), name)

                for mode, m_rows in (("W8A16", 16), ("W8A8", 128)):
                    x_np = _sim_bf16(rng.standard_normal((m_rows, k_in)).astype(np.float32) * 0.5)
                    ref = x_np @ w_bf16.T
                    got = proj.quant_method.apply(proj, _MiniTensor(x_np, "bf16"))._a
                    self.assertEqual(got.shape, (m_rows, n_out))
                    cos = float(np.sum(ref * got) / (np.linalg.norm(ref) * np.linalg.norm(got)))
                    self.assertGreater(cos, 0.999, f"{name} {mode} cos_sim={cos:.6f}")

    def test_megakernel_weights_packer_compatibility_with_load_fp8(self):
        """kn(), kn_fp8(), _lin_in(), _lin_in_fp8(), _shared(), _shared_fp8() handle load-FP8 cleanly."""
        rng = np.random.default_rng(1803)
        with _wave18_stubs(chip="tpu_7x") as st:
            # Stub minimal megakernel symbols imported by qwen38_weights.py.
            mk_pkg = types.ModuleType("vllm_torchtpu.megakernel")
            mk_pkg.__path__ = []
            mk_planner = types.ModuleType("vllm_torchtpu.megakernel.planner")
            mk_blocks = types.ModuleType("vllm_torchtpu.megakernel.blocks")
            mk_blocks.__path__ = []
            mk_gdn = types.ModuleType("vllm_torchtpu.megakernel.blocks.gdn")
            # Layout with non-zero BA padding gap (A_OFF > BA + vh and NLI > A_OFF + vh)
            fake_lay = SimpleNamespace(QKV=128, Z=128, vh=6, BA=256, A_OFF=264, NLI=384)
            mk_gdn.GDNBlock = SimpleNamespace(lin_in_layout=lambda _g, _ex: fake_lay)
            mk_es = types.ModuleType("vllm_torchtpu.megakernel.exec_spec")
            mk_es.ExecSpec = object
            mk_models = types.ModuleType("vllm_torchtpu.megakernel.models")
            mk_models.__path__ = []
            mk_q38 = types.ModuleType("vllm_torchtpu.megakernel.models.qwen38")
            mk_q38.Qwen38Geometry = object
            mk_ops = types.ModuleType("vllm_torchtpu.megakernel.ops")
            mk_ops.FP8 = "fp8"
            mk_ops.rup = lambda x, m: ((x + m - 1) // m) * m
            mk_spec = types.ModuleType("vllm_torchtpu.megakernel.spec")
            mk_spec.ModelSpec = object
            mkr_pkg = types.ModuleType("vllm_torchtpu.megakernel_runtime")
            mkr_pkg.__path__ = [str(SRC / "vllm_torchtpu/megakernel_runtime")]
            q_pkg = types.ModuleType("vllm_torchtpu.layers.adapter.quantization")
            q_pkg.__path__ = []
            q_unq = types.ModuleType("vllm_torchtpu.layers.adapter.quantization.unquantized")
            q_unq.WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
            mkr_wc = types.ModuleType("vllm_torchtpu.megakernel_runtime.weight_collector")
            mkr_wc.WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
            mkr_wc.pack_expert_views_layer = lambda *a, **k: None

            extra = {
                "vllm_torchtpu.megakernel": mk_pkg,
                "vllm_torchtpu.megakernel.planner": mk_planner,
                "vllm_torchtpu.megakernel.blocks": mk_blocks,
                "vllm_torchtpu.megakernel.blocks.gdn": mk_gdn,
                "vllm_torchtpu.megakernel.exec_spec": mk_es,
                "vllm_torchtpu.megakernel.models": mk_models,
                "vllm_torchtpu.megakernel.models.qwen38": mk_q38,
                "vllm_torchtpu.megakernel.ops": mk_ops,
                "vllm_torchtpu.megakernel.spec": mk_spec,
                "vllm_torchtpu.megakernel_runtime": mkr_pkg,
                "vllm_torchtpu.layers.adapter.quantization": q_pkg,
                "vllm_torchtpu.layers.adapter.quantization.unquantized": q_unq,
                "vllm_torchtpu.megakernel_runtime.weight_collector": mkr_wc,
            }
            saved_extra = {k: sys.modules.get(k) for k in extra}
            sys.modules.update(extra)
            try:
                quant_mod = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.quant")
                qw = importlib.import_module("vllm_torchtpu.megakernel_runtime.qwen38_weights")

                H, R = 256, 4
                # Use padded IS=512 (isr=128) with unpadded half=80 (like Qwen3.8 IS=640->padded 1024 on R=8: half=80, isr=128).
                g = SimpleNamespace(H=H, IS=512)
                ex = SimpleNamespace(R=R)
                half = 80
                isr = g.IS // R  # 128

                def _make_proj(n_out, n_in, load_fp8: bool, keep_layout: bool = False):
                    w_np = _sim_bf16(rng.standard_normal((n_out, n_in)).astype(np.float32) * 0.25)
                    p = st["LinearBase"](n_out, n_in)
                    if keep_layout:
                        setattr(p, st["KEEP_VLLM_LAYOUT_ATTR"], True)
                    p.weight = _MiniTensor(w_np, "bf16")
                    if load_fp8:
                        self.assertTrue(quant_mod.enable_fp8_projection(p))
                        p.quant_method.process_weights_after_loading(p)
                    return p, w_np

                # Build BOTH BF16 and load-FP8 copies of identical checkpoint weights.
                qkvz_fp8, w_qkvz = _make_proj(fake_lay.QKV + fake_lay.Z, H, load_fp8=True, keep_layout=True)
                out_fp8, w_out = _make_proj(H, fake_lay.Z, load_fp8=True, keep_layout=False)
                ba_bf16, w_ba = _make_proj(2 * fake_lay.vh, H, load_fp8=False)
                gu_fp8, w_gu = _make_proj(2 * half, H, load_fp8=True, keep_layout=False)
                dn_fp8, w_dn = _make_proj(H, half, load_fp8=True, keep_layout=False)

                # Sanity: gu_fp8 is stored [H, 2*half] = [256, 160] WITHOUT WEIGHT_FLIPPED_ATTR!
                self.assertEqual(gu_fp8.weight.shape, (H, 2 * half))
                self.assertIsNone(getattr(gu_fp8, "_tpu_weight_flipped", None))
                self.assertEqual(qw._shared_gate_up_out_dim(gu_fp8), 2 * half)

                la_fp8 = SimpleNamespace(in_proj_qkvz=qkvz_fp8, in_proj_ba=ba_bf16, out_proj=out_fp8)
                mlp_fp8 = SimpleNamespace(shared_expert=SimpleNamespace(gate_up_proj=gu_fp8, down_proj=dn_fp8))

                # 1) BF16 megakernel helpers dequantize load-FP8 cleanly with cos_sim > 0.999.
                lin_in_bf = qw._lin_in(la_fp8, g, ex)
                lin_out_bf = qw.kn(la_fp8.out_proj, fake_lay.Z, H)
                sh13_bf, sh2_bf = qw._shared(mlp_fp8, g, ex)
                self.assertEqual(lin_in_bf.shape, (H, fake_lay.NLI))
                self.assertEqual(lin_in_bf.dtype, "bf16")
                self.assertEqual(lin_out_bf.shape, (fake_lay.Z, H))
                self.assertEqual(sh13_bf.shape, (H, 2 * isr))
                self.assertEqual(sh2_bf.shape, (isr, H))

                def _cos(a, b):
                    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))

                self.assertGreater(_cos(lin_in_bf._a[:, : fake_lay.QKV + fake_lay.Z], w_qkvz.T), 0.999)
                self.assertGreater(_cos(lin_out_bf._a, w_out.T), 0.999)
                self.assertGreater(_cos(sh13_bf._a[:, :half], w_gu[:half].T), 0.999)
                self.assertGreater(_cos(sh13_bf._a[:, isr : isr + half], w_gu[half:].T), 0.999)
                self.assertGreater(_cos(sh2_bf._a[:half, :], w_dn.T), 0.999)
                # Zero-padded columns/rows stay exact zero.
                self.assertTrue(np.all(sh13_bf._a[:, half:isr] == 0.0))
                self.assertTrue(np.all(sh13_bf._a[:, isr + half :] == 0.0))
                self.assertTrue(np.all(sh2_bf._a[half:, :] == 0.0))

                # 2) FP8 megakernel helpers reuse exact load-FP8 bytes & scales (0-ULP zero-requant!).
                li_q, li_s = qw._lin_in_fp8(la_fp8, g, ex)
                lo_q, lo_s = qw.kn_fp8(la_fp8.out_proj, fake_lay.Z, H)
                sh13_q, sh13_s, sh2_q, sh2_s = qw._shared_fp8(mlp_fp8, g, ex)

                np.testing.assert_array_equal(li_q._a[:, : fake_lay.QKV + fake_lay.Z], qkvz_fp8.weight._a.T)
                np.testing.assert_array_equal(li_s._a[: fake_lay.QKV + fake_lay.Z], qkvz_fp8.weight_scale._a)
                np.testing.assert_array_equal(lo_q._a, out_fp8.weight._a)
                np.testing.assert_array_equal(lo_s._a, out_fp8.weight_scale._a)
                np.testing.assert_array_equal(sh13_q._a[:, :half], gu_fp8.weight._a[:, :half])
                np.testing.assert_array_equal(sh13_q._a[:, isr : isr + half], gu_fp8.weight._a[:, half:])
                np.testing.assert_array_equal(sh13_s._a[:half], gu_fp8.weight_scale._a[:half])
                np.testing.assert_array_equal(sh13_s._a[isr : isr + half], gu_fp8.weight_scale._a[half:])
                np.testing.assert_array_equal(sh13_s._a[half:isr], np.ones(isr - half, np.float32))
                np.testing.assert_array_equal(sh2_q._a[:half, :], dn_fp8.weight._a)
                np.testing.assert_array_equal(sh2_q._a[half:, :], np.zeros((isr - half, H), np.float32))
                np.testing.assert_array_equal(sh2_s._a, dn_fp8.weight_scale._a)

                # 3) On plain BF16 weights, _lin_in_fp8/_shared_fp8 match quantize_fp8_per_channel bit-for-bit.
                p_qkvz_bf = st["LinearBase"](fake_lay.QKV + fake_lay.Z, H)
                p_qkvz_bf.weight = _MiniTensor(w_qkvz, "bf16")
                p_out_bf = st["LinearBase"](H, fake_lay.Z)
                p_out_bf.weight = _MiniTensor(w_out, "bf16")
                p_gu_bf = st["LinearBase"](2 * half, H)
                p_gu_bf.weight = _MiniTensor(w_gu, "bf16")
                p_dn_bf = st["LinearBase"](H, half)
                p_dn_bf.weight = _MiniTensor(w_dn, "bf16")
                la_bf = SimpleNamespace(in_proj_qkvz=p_qkvz_bf, in_proj_ba=ba_bf16, out_proj=p_out_bf)
                mlp_bf = SimpleNamespace(shared_expert=SimpleNamespace(gate_up_proj=p_gu_bf, down_proj=p_dn_bf))

                ref_li_q, ref_li_s = qw.quantize_fp8_per_channel(qw._lin_in(la_bf, g, ex))
                got_li_q, got_li_s = qw._lin_in_fp8(la_bf, g, ex)
                np.testing.assert_array_equal(got_li_q._a, ref_li_q._a)
                np.testing.assert_array_equal(got_li_s._a, ref_li_s._a)

                ref_sh13_bf, ref_sh2_bf = qw._shared(mlp_bf, g, ex)
                ref_s13_q, ref_s13_s = qw.quantize_fp8_per_channel(ref_sh13_bf)
                ref_s2_q, ref_s2_s = qw.quantize_fp8_per_channel(ref_sh2_bf)
                got_s13_q, got_s13_s, got_s2_q, got_s2_s = qw._shared_fp8(mlp_bf, g, ex)
                np.testing.assert_array_equal(got_s13_q._a, ref_s13_q._a)
                np.testing.assert_array_equal(got_s13_s._a, ref_s13_s._a)
                np.testing.assert_array_equal(got_s2_q._a, ref_s2_q._a)
                np.testing.assert_array_equal(got_s2_s._a, ref_s2_s._a)
            finally:
                sys.modules.pop("vllm_torchtpu.megakernel_runtime.qwen38_weights", None)
                for k, orig in saved_extra.items():
                    if orig is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = orig


if __name__ == "__main__":
    unittest.main()
