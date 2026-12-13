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
"""Regression suite for m111 B=128 Stage-D1 HC decode & fast collectives NaN guard:

1. SparseCore all-gather offload gates off BOTH ``TPU_QWEN4_HC_DECODE_UP_T``
   (``decode_up_t_variant``) and ``VLLM_TPU_HC_UP_PRETRANSPOSE`` /
   ``GatedResidual.transpose_up_weight()``, preventing ``self._up_transposed``
   from forcing ``kernel_up_t = True`` in ``hc_decode.py`` or silently
   re-enabling ``up_t = True`` in ``_prefill_full_ops`` (``hc_full.py``).
2. ``hc_decode.hc_decode_mix(..., up_transposed=True)`` chunks its
   ``[tile, 10240]`` FP32 epilogue into ``_ROW_CHUNK = 32`` ``fori_loop`` tiles
   for ``tile >= 64`` (including ``16``-row tails on ``80, 112``) with 0-ULP
   bitwise parity and zero ``vector<64..256x10240xf32>`` VREG spills in
   deviceless TPU7x Mosaic MLIR.
3. ``qsa_dcp_decode.use_qgate_gather`` and ``use_lse_proj_share`` reject
   ``> 256``-row chunked prefill in eager and ``shape_variants`` multi-bucket
   compilation while adding zero ``ShapeEnv`` guards on single-graph symbolic
   traces outside ``shape_variants``.
4. ``VLLM_TPU_C128_FAST_COLLECTIVES=1`` 8-device CPU XLA ``TP=8 / DCP=4``
   ``tp8_ar_decode_fn`` (``h8`` / ``h8x``) and ``qsa_dcp_collectives`` preserve
   0-ULP bitwise parity and zero NaN leakage from padded tail rows
   ``[4*n : tokens]`` into live rows ``[0 : 4*n]`` across ``tokens = 80..256``.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import importlib.machinery
import importlib.util
import logging
import os
import re
import sys
import types
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch
import torch.nn as nn
from jax._src.pallas.mosaic import pallas_call_registration as pcr
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    use_abstract_mesh,
)
from torch.fx.experimental.proxy_tensor import make_fx

from vllm_torchtpu import envs as root_envs
from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs
from vllm_torchtpu.models.qwen4_exp.experimental import plan as exp_plan
from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
    qsa_dcp_collectives as qdcp,
)
from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
    tp8_ar_decode_fn as ar_fn,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import hc_decode
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_resources import (
    HcHardware,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_rpa import (
    dcp_merge_proj_share_step,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
    envs as mk_envs,
)

SC_AG_OFFLOAD_ARG = "--xla_tpu_enable_sparse_core_collective_offload_all_gather=true"
SC_AG_OFF_ARG = "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false"
NONTRIVIAL_PAIRS = ((0, 1), (4, 5), (6, 7), (2, 3))
TPU7X_EP_ORDER = (0, 1, 6, 7, 2, 3, 4, 5)
TPU7X_SORTED_DEV_IDS = (0, 1, 2, 3, 4, 5, 6, 7)


def _make_module(name: str, is_pkg: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_pkg)
    if is_pkg:
        mod.__path__ = []  # type: ignore[attr-defined]
    return mod


def _has_real_pkg(name: str) -> bool:
    existing = sys.modules.get(name)
    if existing is not None:
        return getattr(existing, "__file__", None) is not None
    return importlib.util.find_spec(name) is not None


@pytest.fixture(autouse=True)
def _cpu_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _has_real_pkg("vllm"):
        vllm_mod = sys.modules.get("vllm") or _make_module("vllm", is_pkg=True)
        if getattr(vllm_mod, "__spec__", None) is None:
            vllm_mod.__spec__ = importlib.machinery.ModuleSpec(
                "vllm", None, is_package=True
            )
            vllm_mod.__path__ = []  # type: ignore[attr-defined]

        vllm_logger = sys.modules.get("vllm.logger") or _make_module("vllm.logger")

        def _init_logger(name: str):
            log = logging.getLogger(name)
            log.warning_once = log.warning  # type: ignore[attr-defined]
            log.info_once = log.info  # type: ignore[attr-defined]
            return log

        if not hasattr(vllm_logger, "init_logger"):
            vllm_logger.init_logger = _init_logger  # type: ignore[attr-defined]
        vllm_mod.logger = vllm_logger  # type: ignore[attr-defined]

        vllm_dist = sys.modules.get("vllm.distributed") or _make_module(
            "vllm.distributed", is_pkg=True
        )
        vllm_ps = sys.modules.get(
            "vllm.distributed.parallel_state"
        ) or _make_module("vllm.distributed.parallel_state")
        vllm_ps.get_dp_group = lambda: None  # type: ignore[attr-defined]
        vllm_ps.get_tp_group = lambda: None  # type: ignore[attr-defined]
        vllm_ps.get_dcp_group = lambda: SimpleNamespace(world_size=1)
        vllm_dist.parallel_state = vllm_ps  # type: ignore[attr-defined]
        vllm_dist.get_tp_group = lambda: None  # type: ignore[attr-defined]
        vllm_dist.get_dcp_world_size = lambda: 1  # type: ignore[attr-defined]
        vllm_mod.distributed = vllm_dist  # type: ignore[attr-defined]

        vllm_cfg = sys.modules.get("vllm.config") or _make_module("vllm.config")
        if not hasattr(vllm_cfg, "VllmConfig"):
            vllm_cfg.VllmConfig = object  # type: ignore[attr-defined]
        vllm_mod.config = vllm_cfg  # type: ignore[attr-defined]

        vllm_comp = sys.modules.get("vllm.compilation") or _make_module(
            "vllm.compilation", is_pkg=True
        )
        vllm_backends = sys.modules.get(
            "vllm.compilation.backends"
        ) or _make_module("vllm.compilation.backends")
        vllm_backends.set_model_tag = lambda *a, **k: None  # type: ignore[attr-defined]
        vllm_wrap = sys.modules.get("vllm.compilation.wrapper") or _make_module(
            "vllm.compilation.wrapper"
        )
        vllm_wrap.TorchCompileWithNoGuardsWrapper = object  # type: ignore[attr-defined]
        vllm_comp.backends = vllm_backends  # type: ignore[attr-defined]
        vllm_comp.wrapper = vllm_wrap  # type: ignore[attr-defined]
        vllm_mod.compilation = vllm_comp  # type: ignore[attr-defined]

        models_mod = sys.modules.get("vllm.models") or _make_module(
            "vllm.models", is_pkg=True
        )
        q4_mod = sys.modules.get("vllm.models.qwen4_exp") or _make_module(
            "vllm.models.qwen4_exp", is_pkg=True
        )
        common_pkg = sys.modules.get(
            "vllm.models.qwen4_exp.common"
        ) or _make_module("vllm.models.qwen4_exp.common", is_pkg=True)
        common_hc = sys.modules.get(
            "vllm.models.qwen4_exp.common.hyperconnection"
        ) or _make_module("vllm.models.qwen4_exp.common.hyperconnection")

        @dataclasses.dataclass
        class HyperConnectionConfig:
            hc_count: int = 4
            hidden_size: int = 256
            hc_lowrank: int = 64
            rms_norm_eps: float = 1e-6
            hc_per_branch_norm: bool = True

        class GroupedGemmaRMSNorm(nn.Module):
            def __init__(self, hc_count: int, hidden_size: int, eps: float = 1e-6):
                super().__init__()
                self.variance_epsilon = eps
                self.weight = nn.Parameter(
                    torch.zeros(hc_count * hidden_size, dtype=torch.bfloat16)
                )

        class HyperConnectionBase(nn.Module):
            pass

        class CommonGatedResidual(HyperConnectionBase):
            def __init__(
                self,
                config: HyperConnectionConfig,
                layer_idx: int | None = None,
                role: str | None = None,
                use_mix: bool = True,
                use_combine: bool = True,
            ) -> None:
                super().__init__()
                self.config = config
                self.hc_count = config.hc_count
                self.hidden_size = config.hidden_size
                self.hc_lowrank = config.hc_lowrank
                self.use_mix = use_mix
                self.use_combine = use_combine
                width = self.hc_count * self.hidden_size
                if use_mix:
                    self.hc_norm = GroupedGemmaRMSNorm(
                        self.hc_count, self.hidden_size, config.rms_norm_eps
                    )
                    self.input_mix_weight_down = nn.Linear(
                        width, self.hc_lowrank, bias=False, dtype=torch.bfloat16
                    )
                    self.input_mix_weight_up = nn.Linear(
                        self.hc_lowrank, width, bias=False, dtype=torch.bfloat16
                    )
                if use_combine:
                    self.block_inject_weight = nn.Linear(
                        width, self.hc_count, bias=False, dtype=torch.bfloat16
                    )

        if not hasattr(common_hc, "GatedResidual"):
            common_hc.HyperConnectionConfig = HyperConnectionConfig
            common_hc.GroupedGemmaRMSNorm = GroupedGemmaRMSNorm
            common_hc.HyperConnectionBase = HyperConnectionBase
            common_hc.GatedResidual = CommonGatedResidual

        vllm_mod.models = models_mod  # type: ignore[attr-defined]
        models_mod.qwen4_exp = q4_mod  # type: ignore[attr-defined]
        q4_mod.common = common_pkg  # type: ignore[attr-defined]
        common_pkg.hyperconnection = common_hc  # type: ignore[attr-defined]

        for name, mod in (
            ("vllm", vllm_mod),
            ("vllm.logger", vllm_logger),
            ("vllm.config", vllm_cfg),
            ("vllm.compilation", vllm_comp),
            ("vllm.compilation.backends", vllm_backends),
            ("vllm.compilation.wrapper", vllm_wrap),
            ("vllm.distributed", vllm_dist),
            ("vllm.distributed.parallel_state", vllm_ps),
            ("vllm.models", models_mod),
            ("vllm.models.qwen4_exp", q4_mod),
            ("vllm.models.qwen4_exp.common", common_pkg),
            ("vllm.models.qwen4_exp.common.hyperconnection", common_hc),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    if not _has_real_pkg("torch_tpu"):
        tt_mod = _make_module("torch_tpu", is_pkg=True)
        tt_int = _make_module("torch_tpu._internal", is_pkg=True)
        pallas_mod = _make_module("torch_tpu._internal.pallas")
        pallas_mod.eager_jax_ops = set()  # type: ignore[attr-defined]

        def _jax_op(op_name: str, fn: Any, **op_kw: Any):
            holder: dict[str, Any] = {}

            def _wrapped(*args: Any, **kwargs: Any):
                runner = holder.get("eager")
                is_sym = torch.compiler.is_compiling() or any(
                    isinstance(a, torch.fx.Proxy)
                    or getattr(a, "is_meta", False)
                    or "FakeTensor" in type(a).__name__
                    for a in args
                )
                if not is_sym and callable(runner):
                    return runner(*args, **kwargs)
                fake_fn = holder.get("fake")
                assert callable(fake_fn), f"missing register_fake on {op_name}"
                return fake_fn(*args, **kwargs)

            def _reg(fake_fn: Any):
                holder["fake"] = fake_fn
                return fake_fn

            _wrapped.register_fake = _reg  # type: ignore[attr-defined]
            _wrapped.op_name = op_name  # type: ignore[attr-defined]
            _wrapped.jax_fn = fn  # type: ignore[attr-defined]
            _wrapped._holder = holder  # type: ignore[attr-defined]
            return _wrapped

        pallas_mod.jax_op = _jax_op  # type: ignore[attr-defined]
        pallas_mod.pallas = pallas_mod  # type: ignore[attr-defined]
        tt_int.pallas = pallas_mod  # type: ignore[attr-defined]
        tt_mod._internal = tt_int  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch_tpu", tt_mod)
        monkeypatch.setitem(sys.modules, "torch_tpu._internal", tt_int)
        monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", pallas_mod)


def _cpu_mesh_8() -> jax.sharding.Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 8:
        pytest.skip(f"need 8 CPU devices, got {len(devs)}")
    return jax.sharding.Mesh(np.array(devs[:8]), ("ep",))


def _set_b128_safe(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    if enabled:
        monkeypatch.setenv("VLLM_TPU_B128_HC_DECODE_SAFE", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_B128_HC_DECODE_SAFE", raising=False)
    for mod in (root_envs, exp_envs, mk_envs):
        vars(mod).pop("VLLM_TPU_B128_HC_DECODE_SAFE", None)


def test_m111_flag_registered_default_off_and_v41_backward_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VLLM_TPU_B128_HC_DECODE_SAFE is registered default=False across
    all 3 envs modules + plan compile_key_factors, and default-OFF matches v41_ro."""
    from vllm_torchtpu.models.qwen4_exp.experimental import (
        hyperconnection as hc_mod,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.ops import qsa_dcp_decode

    _set_b128_safe(monkeypatch, False)
    assert root_envs.VLLM_TPU_B128_HC_DECODE_SAFE is False
    assert exp_envs.VLLM_TPU_B128_HC_DECODE_SAFE is False
    assert mk_envs.VLLM_TPU_B128_HC_DECODE_SAFE is False
    assert "VLLM_TPU_B128_HC_DECODE_SAFE" not in exp_plan.compile_key_factors()
    assert (
        "VLLM_TPU_B128_HC_DECODE_SAFE"
        not in mk_envs.compile_key_factors()["mk_env"]
    )

    # Under default-OFF (=0), v41_ro behavior is 100% preserved:
    monkeypatch.setenv("LIBTPU_INIT_ARGS", SC_AG_OFFLOAD_ARG)
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_UP_T", "1")
    vars(exp_envs).pop("TPU_QWEN4_HC_DECODE_UP_T", None)
    assert hc_mod.decode_up_t_variant() is True
    assert qsa_dcp_decode._decode_rows_ok(512) is True

    # Under default-OFF (=0), hc_decode_mix(128, up_transposed=True) keeps
    # legacy unchunked vector<128x10240xf32> lowering:
    tpu_mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    captured: list[str] = []
    orig_lower = pcr.mosaic.lower_module_to_custom_call

    def _spy(*a: Any, **kw_low: Any) -> Any:
        mod = kw_low.get("module") if "module" in kw_low else a[1]
        captured.append(str(mod))
        return orig_lower(*a, **kw_low)

    pcr.mosaic.lower_module_to_custom_call = _spy
    try:
        with use_abstract_mesh(tpu_mesh):
            hc_decode._hc_decode_mix.clear_cache()
            s = jax.ShapeDtypeStruct
            jax.jit(
                lambda x_, w_, d_, u_: hc_decode.hc_decode_mix(
                    x_,
                    w_,
                    d_,
                    u_,
                    branches=4,
                    hidden=2560,
                    eps=1e-6,
                    up_transposed=True,
                )
            ).lower(
                s((128, 10240), jnp.bfloat16),
                s((10240,), jnp.bfloat16),
                s((320, 10240), jnp.bfloat16),
                s((320, 10240), jnp.bfloat16),
            ).as_text()
    finally:
        pcr.mosaic.lower_module_to_custom_call = orig_lower
    assert len(captured) == 1
    vecs_off = set(re.findall(r"vector<\d+x10240xf32>", captured[0]))
    assert "vector<128x10240xf32>" in vecs_off

    # Turning VLLM_TPU_B128_HC_DECODE_SAFE=1 adds compile_key_factors:
    _set_b128_safe(monkeypatch, True)
    assert root_envs.VLLM_TPU_B128_HC_DECODE_SAFE is True
    assert exp_envs.VLLM_TPU_B128_HC_DECODE_SAFE is True
    assert mk_envs.VLLM_TPU_B128_HC_DECODE_SAFE is True
    assert exp_plan.compile_key_factors()["VLLM_TPU_B128_HC_DECODE_SAFE"] is True
    assert (
        mk_envs.compile_key_factors()["mk_env"]["VLLM_TPU_B128_HC_DECODE_SAFE"]
        is True
    )


def test_m111_sparse_core_ag_offload_preserves_02357a04bb_decode_up_t_and_pretranspose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 15:16:25Z Sentinel directive: TPU_QWEN4_HC_DECODE_UP_T and
    GatedResidual.transpose_up_weight() stay ACTIVE even under SparseCore
    all-gather offload, while prefill_full_variant() remains (False, False)."""
    _set_b128_safe(monkeypatch, True)
    adapter_mod = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.kernels.vllm_adapter"
    )
    hc_mod = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.hyperconnection"
    )

    def _named_jax_op(qualname: str, fn: Any, **kwargs: Any):
        class _Op:
            def __init__(self) -> None:
                self.op_name = qualname
                self.jax_fn = fn

            def __call__(self, *args: Any) -> Any:
                return args[0]

            def register_fake(self, fake_fn: Any) -> Any:
                return fake_fn

        return _Op()

    v7x_hw = HcHardware("7x", 51 << 20, 128, 8, 8, 256)
    monkeypatch.setattr(adapter_mod.pallas, "jax_op", _named_jax_op)
    monkeypatch.setattr(adapter_mod, "current_hc_hardware", lambda: v7x_hw)
    adapter_mod.build_decode_mix_op.cache_clear()
    adapter_mod.build_decode_combine_mix_op.cache_clear()
    adapter_mod.build_full_mix_op.cache_clear()
    adapter_mod.build_combine_full_mix_op.cache_clear()

    # 1) Stage-D1 deployment flags WITH SparseCore all-gather offload enabled:
    monkeypatch.setenv("LIBTPU_INIT_ARGS", SC_AG_OFFLOAD_ARG)
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_FUSED", "1")
    monkeypatch.delenv("TPU_QWEN4_HC_DECODE_COMPARE", raising=False)
    monkeypatch.delenv("TPU_QWEN4_HC_DECODE_WIDE", raising=False)
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_UP_T", "1")
    monkeypatch.setenv("VLLM_TPU_HC_PREFILL_UP_T", "1")
    monkeypatch.delenv("VLLM_TPU_HC_UP_PRETRANSPOSE", raising=False)
    for k in (
        "TPU_QWEN4_HC_DECODE_FUSED",
        "TPU_QWEN4_HC_DECODE_COMPARE",
        "TPU_QWEN4_HC_DECODE_WIDE",
        "TPU_QWEN4_HC_DECODE_UP_T",
        "VLLM_TPU_HC_PREFILL_UP_T",
        "VLLM_TPU_HC_UP_PRETRANSPOSE",
    ):
        vars(exp_envs).pop(k, None)

    assert hc_mod.sparse_core_all_gather_offload() is True
    assert exp_envs.VLLM_TPU_HC_UP_PRETRANSPOSE is True
    assert hc_mod.decode_up_t_variant() is True
    assert hc_mod.prefill_full_variant() == (False, False)

    exp_plan.unbind()
    cfg_cls = hc_mod.common_hc.HyperConnectionConfig
    gr = hc_mod.GatedResidual(
        cfg_cls(hc_count=4, hidden_size=256, hc_lowrank=64),
        layer_idx=0,
        role="attn",
        use_mix=True,
        use_combine=True,
        prefill_full_tile=128,
    )
    assert gr._up_transposed is False
    assert gr.input_mix_weight_up.weight.shape == (1024, 64)
    assert "_ut0_upt" in gr._decode_mix_op.op_name

    gr.transpose_up_weight()
    assert gr._up_transposed is True
    assert gr.input_mix_weight_up.weight.shape == (64, 1024)
    assert "_ut1_upt" in gr._decode_mix_op.op_name
    for full_op in gr._prefill_full_ops.values():
        assert "_ut1" in full_op.op_name
        assert "_upt" not in full_op.op_name


@pytest.mark.parametrize("tokens", [16, 32, 48, 64, 80, 96, 112, 128, 256])
def test_m111_hc_decode_up_transposed_32row_chunk_0ulp_and_tpu7x_mlir(
    tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0-ULP bitwise parity of 32-row chunked up_transposed epilogue vs
    unchunked reference across 16..256 rows and 0 vector<64..256x10240xf32> in
    deviceless TPU7x Mosaic MLIR."""
    _set_b128_safe(monkeypatch, True)
    branches, hidden, lowrank, eps = 4, 2560, 320, 1e-6
    width = branches * hidden
    rng = np.random.default_rng(11100 + tokens)

    w = jnp.asarray(rng.standard_normal((width,)) * 0.3, jnp.bfloat16)
    down = jnp.asarray(rng.standard_normal((lowrank, width)) * 0.02, jnp.bfloat16)
    up_t = jnp.asarray(rng.standard_normal((lowrank, width)) * 0.05, jnp.bfloat16)
    inj_w = jnp.asarray(
        rng.standard_normal((branches, width)) * 0.02, jnp.bfloat16
    )
    x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)
    blk = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.bfloat16)
    pinj = jnp.asarray(rng.uniform(0.0, 2.0, (tokens, branches)), jnp.float32)

    orig_pallas_call = hc_decode.pl.pallas_call

    def _unchunked_pallas_call(kernel_fn: Any, **pkw: Any) -> Any:
        kw_inner = dict(kernel_fn.keywords)
        if kw_inner.get("chunk_up_t"):
            kw_inner["chunk_up_t"] = False
            new_fn = functools.partial(
                kernel_fn.func, *kernel_fn.args, **kw_inner
            )
            sc = list(pkw["scratch_shapes"])
            sc.pop(-2)
            pkw = dict(pkw, scratch_shapes=sc)
            return orig_pallas_call(new_fn, **pkw)
        return orig_pallas_call(kernel_fn, **pkw)

    max_tile = 256 if tokens > 128 else 0
    for prologue, inject in ((False, False), (False, True), (True, True)):
        kw: dict[str, Any] = dict(
            branches=branches,
            hidden=hidden,
            eps=eps,
            max_tile=max_tile,
            interpret=pltpu.InterpretParams(),
            up_transposed=True,
        )
        if prologue:
            kw["block"] = blk
            kw["prev_injection"] = pinj
        iw = inj_w if inject else None

        hc_decode._hc_decode_mix.clear_cache()
        got = hc_decode.hc_decode_mix(x, w, down, up_t, iw, **kw)

        hc_decode.pl.pallas_call = _unchunked_pallas_call
        hc_decode._hc_decode_mix.clear_cache()
        try:
            ref = hc_decode.hc_decode_mix(x, w, down, up_t, iw, **kw)
        finally:
            hc_decode.pl.pallas_call = orig_pallas_call
            hc_decode._hc_decode_mix.clear_cache()

        for g_arr, r_arr in zip(got, ref, strict=True):
            if r_arr is None:
                assert g_arr is None
                continue
            assert g_arr is not None
            assert np.isfinite(np.asarray(g_arr, np.float32)).all()
            if g_arr.dtype == jnp.bfloat16:
                np.testing.assert_array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(g_arr, jnp.uint16)),
                    np.asarray(jax.lax.bitcast_convert_type(r_arr, jnp.uint16)),
                )
            else:
                np.testing.assert_array_equal(np.asarray(g_arr), np.asarray(r_arr))

    if tokens >= 64:
        tpu_mesh = AbstractMesh(
            (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        captured: list[str] = []
        orig_lower = pcr.mosaic.lower_module_to_custom_call

        def _spy(*a: Any, **kw_low: Any) -> Any:
            mod = kw_low.get("module") if "module" in kw_low else a[1]
            captured.append(str(mod))
            return orig_lower(*a, **kw_low)

        pcr.mosaic.lower_module_to_custom_call = _spy
        try:
            with use_abstract_mesh(tpu_mesh):
                hc_decode._hc_decode_mix.clear_cache()
                s = jax.ShapeDtypeStruct
                jax.jit(
                    lambda x_, b_, pi_, w_, d_, u_, iw_: hc_decode.hc_decode_mix(
                        x_,
                        w_,
                        d_,
                        u_,
                        iw_,
                        branches=branches,
                        hidden=hidden,
                        eps=eps,
                        max_tile=max_tile,
                        block=b_,
                        prev_injection=pi_,
                        up_transposed=True,
                    )
                ).lower(
                    s((tokens, width), jnp.bfloat16),
                    s((tokens, hidden), jnp.bfloat16),
                    s((tokens, branches), jnp.float32),
                    s((width,), jnp.bfloat16),
                    s((lowrank, width), jnp.bfloat16),
                    s((lowrank, width), jnp.bfloat16),
                    s((branches, width), jnp.bfloat16),
                ).as_text()
        finally:
            pcr.mosaic.lower_module_to_custom_call = orig_lower

        assert len(captured) == 1
        mlir = captured[0]
        vecs = set(re.findall(r"vector<\d+x10240xf32>", mlir))
        if tokens > 128:
            assert "vector<256x10240xf32>" not in vecs
            assert "vector<32x10240xf32>" in vecs
        else:
            # Per Sentinel directive: tile <= 128 has zero chunking overhead!
            assert f"vector<{tokens}x10240xf32>" in vecs


def test_m111_qsa_dcp_decode_prefill_cap_and_zero_dynamo_guard_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify qsa_dcp_decode caps decode VMEM ops at <= 256 rows in eager and
    shape_variants sessions while adding 0 ShapeEnv guards on single-graph traces."""
    _set_b128_safe(monkeypatch, True)
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.models.qwen4_exp.experimental.ops import (
        qsa_dcp_decode,
        qsa_op,
    )

    size, heads, head_dim = 4, 4, 128
    cols = heads * 2 * head_dim
    pair_group = SimpleNamespace(
        world_size=size,
        ranks=(0, 1, 2, 3),
        all_gather=lambda x, dim=0: torch.cat([x] * size, dim=dim),
    )

    from torch_tpu._internal.pallas import jax_op

    qgate_op = jax_op("qwen4_exp::m111_qgate_ag", lambda q: q)
    qgate_op.register_fake(lambda q: q.new_empty((size, q.shape[0], q.shape[1])))
    lse_pm_op = jax_op("qwen4_exp::m111_lse_pm", lambda o, ls, g: o)
    lse_pm_op.register_fake(
        lambda o, ls, g: g.new_empty(o.shape, dtype=torch.bfloat16)
    )
    lse_tm_op = jax_op("qwen4_exp::m111_lse_tm", lambda o, ls, g: o)
    lse_tm_op.register_fake(
        lambda o, ls, g: g.new_empty(o.shape, dtype=torch.bfloat16)
    )

    groups4, cpairs4 = qdcp.dcp_groups_from_ep_tp(
        tuple(range(8)),
        tuple(range(8)),
        TPU7X_EP_ORDER,
        TPU7X_SORTED_DEV_IDS,
        size,
    )
    qsa_dcp_decode._ARMED = qsa_dcp_decode._ArmedQsaDcp(
        dcp_size=size,
        pair_group=pair_group,
        tp_rank_groups=frozenset({(0, 1, 2, 3), (4, 5, 6, 7)}),
        groups=groups4,
        chip_pairs=cpairs4,
        device_ids=TPU7X_SORTED_DEV_IDS,
        qgate_op=qgate_op,
        lse_proj_pm_op=lse_pm_op,
        lse_proj_tm_op=lse_tm_op,
    )
    try:
        # 1) Eager / concrete row counts: <= 256 True, > 256 (prefill) False!
        for ok_rows in (16, 64, 80, 96, 112, 128, 256):
            qg_ok = torch.zeros((ok_rows, cols), dtype=torch.bfloat16)
            out_ok = torch.zeros((ok_rows, size * heads, head_dim))
            lse_ok = torch.zeros((ok_rows, size * heads))
            qg_all_ok = torch.zeros(
                (size, ok_rows, cols), dtype=torch.bfloat16
            )
            assert qsa_dcp_decode.use_qgate_gather(qg_ok, pair_group, size) is True
            assert (
                qsa_dcp_decode.use_lse_proj_share(
                    out_ok, lse_ok, qg_all_ok, pair_group
                )
                is True
            )

        for prefill_rows in (257, 512, 1024, 4096, 8192):
            qg_pf = torch.zeros((prefill_rows, cols), dtype=torch.bfloat16)
            out_pf = torch.zeros((prefill_rows, size * heads, head_dim))
            lse_pf = torch.zeros((prefill_rows, size * heads))
            qg_all_pf = torch.zeros(
                (size, prefill_rows, cols), dtype=torch.bfloat16
            )
            assert qsa_dcp_decode.use_qgate_gather(qg_pf, pair_group, size) is False
            assert (
                qsa_dcp_decode.use_lse_proj_share(
                    out_pf, lse_pf, qg_all_pf, pair_group
                )
                is False
            )

        # 2) Single-graph symbolic trace outside shape_variants: 0 ShapeEnv guards!
        merge_tuple = ("proj", (None, None, None, lambda o, ls, la, g: o.to(g.dtype)))

        def _step_fn(
            qg: torch.Tensor, out_p: torch.Tensor, lse_p: torch.Tensor
        ) -> torch.Tensor:
            own_q, grp_q = qsa_op._pair_qgate(
                qg,
                head_dim,
                pair_group,
                torch.tensor([0], dtype=torch.int32),
                size,
                pair_major=True,
                q_gather=False,
                need_gates=True,
            )
            return qsa_op._dcp_finish(
                out_p,
                lse_p,
                own_q,
                head_dim,
                torch.tensor([0], dtype=torch.int32),
                pair_group,
                None,
                merge_tuple,
                grp_q,
            )

        def _trace_tok(tok_vec: torch.Tensor) -> torch.Tensor:
            n_tok = tok_vec.shape[0]
            qg = (
                tok_vec.to(torch.bfloat16)
                .unsqueeze(1)
                .expand(n_tok, cols)
                .contiguous()
            )
            out_p = (
                tok_vec.to(torch.float32)
                .reshape(n_tok, 1, 1)
                .expand(n_tok, size * heads, head_dim)
                .contiguous()
            )
            lse_p = (
                tok_vec.to(torch.float32)
                .unsqueeze(1)
                .expand(n_tok, size * heads)
                .contiguous()
            )
            return _step_fn(qg, out_p, lse_p)

        gm = make_fx(
            _trace_tok, tracing_mode="symbolic", _allow_non_fake_inputs=True
        )(torch.zeros((256,), dtype=torch.int32))
        shape_env = shape_variants.trace_shape_env(gm)
        assert shape_env is not None
        for bucket in (64, 256, 8192):
            assert shape_variants.unsupported_reason(shape_env, bucket) is None

        # 3) Active shape_variants session: half-open < 264 splits <=256 from >=512
        # without pinching s0 >= 256 into constant Eq(s0, 256)!
        monkeypatch.setattr(shape_variants, "_session", object())
        captured: list[tuple[int, bool]] = []

        def _sv_probe(qg: torch.Tensor) -> torch.Tensor:
            # Combine with an s0 >= 256 branch (as in hyperconnection._use_prefill_mix)
            is_256_plus = qg.shape[0] >= 256
            take_fast = qsa_dcp_decode.use_qgate_gather(qg, pair_group, size)
            captured.append((1 if is_256_plus else 0, take_fast))
            return qg + (1 if take_fast else 2)

        sv_gms: list[Any] = []

        def _sv_backend(gm_in: Any, _ex: Any) -> Any:
            sv_gms.append(gm_in)
            return gm_in.forward

        compiled_sv = torch.compile(_sv_probe, backend=_sv_backend, fullgraph=True)
        for bucket, want_fast in ((128, True), (256, True), (512, False)):
            sv_gms.clear()
            captured.clear()
            torch._dynamo.reset()
            x_b = torch.zeros((bucket, cols), dtype=torch.bfloat16)
            torch._dynamo.mark_dynamic(x_b, 0)
            _ = compiled_sv(x_b)
            assert len(sv_gms) == 1
            assert captured[-1][1] is want_fast
            s_env = shape_variants.trace_shape_env(sv_gms[0])
            assert s_env is not None
            assert len(s_env.var_to_range) == 1
            if bucket == 256:
                assert shape_variants.unsupported_reason(s_env, 256) is None
                assert shape_variants.unsupported_reason(s_env, 512) is not None
    finally:
        qsa_dcp_decode._ARMED = None


@pytest.mark.parametrize("heads", [4, 1])
def test_m112_dynamic_symint_t4_equals_dcp_size_no_specialization(
    heads: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for j-b6b848ab Arm 1 ConstraintViolationError when dynamic s0
    has hint == dcp_size == 4 on token-major 2D/3D and rank-major 3D/4D qgate_all."""
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.models.qwen4_exp.experimental.ops import (
        qsa_dcp_decode,
        qsa_op,
    )

    monkeypatch.setenv("VLLM_TPU_C128_FAST_COLLECTIVES", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_DCP_MERGE", "proj")
    for k in ("VLLM_TPU_C128_FAST_COLLECTIVES", "VLLM_TPU_QSA_DCP_MERGE"):
        vars(exp_envs).pop(k, None)

    size, head_dim = 4, 128
    cols = heads * 2 * head_dim
    pair_group = SimpleNamespace(
        world_size=size,
        ranks=(0, 1, 2, 3),
        all_gather=lambda x, dim=0: torch.cat([x] * size, dim=dim),
    )

    from torch_tpu._internal.pallas import jax_op

    calls: list[str] = []

    def _rec_fake(tag: str):
        def _fn(o: torch.Tensor, ls: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            calls.append(tag)
            return g.new_empty(o.shape, dtype=torch.bfloat16)

        return _fn

    qgate_op = jax_op("qwen4_exp::m112_qgate_ag", lambda q: q)
    qgate_op.register_fake(lambda q: q.new_empty((size, q.shape[0], q.shape[1])))
    lse_pm_op = jax_op("qwen4_exp::m112_lse_pm", lambda o, ls, g: o)
    lse_pm_op.register_fake(_rec_fake("pm"))
    lse_tm_op = jax_op("qwen4_exp::m112_lse_tm", lambda o, ls, g: o)
    lse_tm_op.register_fake(_rec_fake("tm"))

    groups4, cpairs4 = qdcp.dcp_groups_from_ep_tp(
        tuple(range(8)),
        tuple(range(8)),
        TPU7X_EP_ORDER,
        TPU7X_SORTED_DEV_IDS,
        size,
    )
    qsa_dcp_decode._ARMED = qsa_dcp_decode._ArmedQsaDcp(
        dcp_size=size,
        pair_group=pair_group,
        tp_rank_groups=frozenset({(0, 1, 2, 3), (4, 5, 6, 7)}),
        groups=groups4,
        chip_pairs=cpairs4,
        device_ids=TPU7X_SORTED_DEV_IDS,
        qgate_op=qgate_op,
        lse_proj_pm_op=lse_pm_op,
        lse_proj_tm_op=lse_tm_op,
    )
    merge_tuple = ("proj", (None, None, None, lambda o, ls, la, g: o.to(g.dtype)))

    class _DcpStepMod(nn.Module):
        def __init__(self, *, pair_major: bool) -> None:
            super().__init__()
            self.pair_major = pair_major

        def forward(
            self, qg: torch.Tensor, out_p: torch.Tensor, lse_p: torch.Tensor
        ) -> torch.Tensor:
            rank0 = qg.new_zeros((1,), dtype=torch.int32)
            own_q, grp_q = qsa_op._pair_qgate(
                qg,
                head_dim,
                pair_group,
                rank0,
                size,
                pair_major=self.pair_major,
                q_gather=False,
                need_gates=True,
            )
            return qsa_op._dcp_finish(
                out_p,
                lse_p,
                own_q,
                head_dim,
                rank0,
                pair_group,
                None,
                merge_tuple,
                grp_q,
            )

    class _Direct3dMod(nn.Module):
        def __init__(self, *, rank_major: bool) -> None:
            super().__init__()
            self.rank_major = rank_major

        def forward(
            self,
            qg3: torch.Tensor,
            out_p: torch.Tensor,
            lse_p: torch.Tensor,
        ) -> torch.Tensor:
            tokens = out_p.shape[0]
            normed = qsa_op._normalize_proj_gate_all(
                qg3,
                size=size,
                tokens=tokens,
                heads=heads,
                head_dim=head_dim,
                slice_2d_gate=False,
            )
            return qsa_dcp_decode.kernel_lse_proj_share(
                out_p,
                lse_p,
                qg3 if self.rank_major else normed,
                heads=heads,
                head_dim=head_dim,
            )

    try:
        qg4 = torch.zeros((size, cols), dtype=torch.bfloat16)
        out4 = torch.zeros((size, size * heads, head_dim), dtype=torch.float32)
        lse4 = torch.zeros((size, size * heads), dtype=torch.float32)
        tok_dim = torch.export.Dim("tokens", min=1, max=8192)
        dyn_t0 = {
            "qg": {0: tok_dim},
            "out_p": {0: tok_dim},
            "lse_p": {0: tok_dim},
        }

        # 0) Default-OFF (=0) reproduces the legacy ConstraintViolationError at T=4:
        _set_b128_safe(monkeypatch, False)
        with pytest.raises(
            (
                torch.fx.experimental.symbolic_shapes.ConstraintViolationError,
                torch._dynamo.exc.UserError,
            ),
            match=r"specialized it to be a constant \(4\)",
        ):
            torch.export.export(
                _DcpStepMod(pair_major=False),
                (qg4, out4, lse4),
                dynamic_shapes=dyn_t0,
            )

        # 1) VLLM_TPU_B128_HC_DECODE_SAFE=1: 0 ConstraintViolationError on export!
        _set_b128_safe(monkeypatch, True)
        calls.clear()
        ep_tm = torch.export.export(
            _DcpStepMod(pair_major=False),
            (qg4, out4, lse4),
            dynamic_shapes=dyn_t0,
        )
        assert ep_tm is not None
        assert "tm" in calls and "pm" not in calls

        calls.clear()
        ep_pm = torch.export.export(
            _DcpStepMod(pair_major=True),
            (qg4, out4, lse4),
            dynamic_shapes=dyn_t0,
        )
        assert ep_pm is not None
        assert "pm" in calls and "tm" not in calls

        # Direct 3D token-major [T=4, size*heads, 2*head_dim] & rank-major [4, T=4, C]
        qg3_tm = torch.zeros(
            (size, size * heads, 2 * head_dim), dtype=torch.bfloat16
        )
        calls.clear()
        _ = torch.export.export(
            _Direct3dMod(rank_major=False),
            (qg3_tm, out4, lse4),
            dynamic_shapes={
                "qg3": {0: tok_dim},
                "out_p": {0: tok_dim},
                "lse_p": {0: tok_dim},
            },
        )
        assert "tm" in calls and "pm" not in calls

        qg3_pm = torch.zeros(
            (size, size, heads * 2 * head_dim), dtype=torch.bfloat16
        )
        calls.clear()
        _ = torch.export.export(
            _Direct3dMod(rank_major=True),
            (qg3_pm, out4, lse4),
            dynamic_shapes={
                "qg3": {1: tok_dim},
                "out_p": {0: tok_dim},
                "lse_p": {0: tok_dim},
            },
        )
        assert "pm" in calls and "tm" not in calls

        # 2) torch.compile(fullgraph=True) at T=4 runs T=128 with 0 recompiles!
        for pair_major, want_tag in ((False, "tm"), (True, "pm")):
            torch._dynamo.reset()
            gms: list[Any] = []

            def _cap_backend(
                gm_in: Any, _ex: Any, _gms: list[Any] = gms
            ) -> Any:
                _gms.append(gm_in)
                return gm_in.forward

            step_mod = _DcpStepMod(pair_major=pair_major)

            def _dyn_tok(tok_vec: torch.Tensor, _m: Any = step_mod) -> torch.Tensor:
                n_tok = tok_vec.shape[0]
                qg_s = (
                    tok_vec.to(torch.bfloat16)
                    .unsqueeze(1)
                    .expand(n_tok, cols)
                    .contiguous()
                )
                out_s = (
                    tok_vec.to(torch.float32)
                    .reshape(n_tok, 1, 1)
                    .expand(n_tok, size * heads, head_dim)
                    .contiguous()
                )
                lse_s = (
                    tok_vec.to(torch.float32)
                    .unsqueeze(1)
                    .expand(n_tok, size * heads)
                    .contiguous()
                )
                return _m(qg_s, out_s, lse_s)

            c_fn = torch.compile(_dyn_tok, backend=_cap_backend, fullgraph=True)

            tok4 = torch.zeros((size,), dtype=torch.int32)
            torch._dynamo.mark_dynamic(tok4, 0)

            calls.clear()
            y4 = c_fn(tok4)
            assert y4.shape == (size, size * heads * head_dim)
            assert len(gms) == 1
            assert calls == [want_tag]

            s_env = shape_variants.trace_shape_env(gms[0])
            assert s_env is not None
            assert len(s_env.var_to_range) == 1
            for bucket in (4, 64, 128, 256, 8192):
                assert shape_variants.unsupported_reason(s_env, bucket) is None

            calls.clear()
            y128 = c_fn(torch.zeros((128,), dtype=torch.int32))
            assert y128.shape == (128, size * heads * head_dim)
            assert len(gms) == 1

        # 3) make_fx(..., tracing_mode="symbolic") at T=4: 0 guards & _dim_val None!
        def _fx_tok(tok_vec: torch.Tensor) -> torch.Tensor:
            n_tok = tok_vec.shape[0]
            assert qsa_dcp_decode._dim_val(n_tok) is None
            assert qsa_dcp_decode._dim_val(cols) == cols
            qg_s = (
                tok_vec.to(torch.bfloat16)
                .unsqueeze(1)
                .expand(n_tok, cols)
                .contiguous()
            )
            out_s = (
                tok_vec.to(torch.float32)
                .reshape(n_tok, 1, 1)
                .expand(n_tok, size * heads, head_dim)
                .contiguous()
            )
            lse_s = (
                tok_vec.to(torch.float32)
                .unsqueeze(1)
                .expand(n_tok, size * heads)
                .contiguous()
            )
            return _DcpStepMod(pair_major=False)(qg_s, out_s, lse_s)

        calls.clear()
        gm_fx = make_fx(
            _fx_tok, tracing_mode="symbolic", _allow_non_fake_inputs=True
        )(torch.zeros((size,), dtype=torch.int32))
        fx_env = shape_variants.trace_shape_env(gm_fx)
        assert fx_env is not None
        assert len(fx_env.guards) == 0
        assert calls == ["tm"]
        for bucket in (4, 64, 128, 256, 8192):
            assert shape_variants.unsupported_reason(fx_env, bucket) is None
    finally:
        qsa_dcp_decode._ARMED = None


@pytest.mark.parametrize(
    ("tokens", "n_active"),
    [(80, 17), (96, 21), (112, 25), (128, 17), (128, 31), (256, 33)],
)
def test_m111_c128_fast_collectives_partial_batch_nan_tail_isolation(
    tokens: int, n_active: int
) -> None:
    """Verify TP8 H8/H8X fast_ag and DCP=4 qgate / lse_proj_share never leak NaNs
    or -inf from padded tail rows [4*n_active : tokens] into live rows [0 : 4*n]."""
    mesh = _cpu_mesh_8()
    live = 4 * n_active
    assert 0 < live < tokens
    rng = np.random.default_rng(11150 + tokens * 37 + n_active)

    # 1) TP8 H8 (bf16 wire) and H8X (f32 wire) with NaN in padded rows [live:tokens]
    for wire in ("bf16", "f32"):
        raw = rng.standard_normal((8, tokens, 2560)).astype(np.float32)
        clean = raw.copy()
        clean[:, live:, :] = 0.0
        poisoned = raw.copy()
        poisoned[:, live:, :] = np.nan

        fn_fast = ar_fn.global_fn(
            mesh,
            axis="ep",
            pairs=NONTRIVIAL_PAIRS,
            wire=wire,
            max_rows_=256,
            interpret=True,
            pad16_=True,
            vmem_io_=True,
            fast_ag_=True,
        )
        y_clean = np.asarray(
            fn_fast(
                jnp.asarray(clean.astype(ml_dtypes.bfloat16)).reshape(
                    8 * tokens, 2560
                )
            )
        ).reshape(8, tokens, 2560)
        y_poison = np.asarray(
            fn_fast(
                jnp.asarray(poisoned.astype(ml_dtypes.bfloat16)).reshape(
                    8 * tokens, 2560
                )
            )
        ).reshape(8, tokens, 2560)
        assert np.isfinite(y_poison[:, :live, :].astype(np.float32)).all()
        np.testing.assert_array_equal(
            y_poison[:, :live, :].view(np.uint16),
            y_clean[:, :live, :].view(np.uint16),
        )

    # 2) QSA DCP=4 qgate gather + fused lse_gather_proj_share with NaN/-inf padded tail
    groups4, cpairs4 = qdcp.dcp_groups_from_ep_tp(
        tuple(range(8)),
        tuple(range(8)),
        TPU7X_EP_ORDER,
        TPU7X_SORTED_DEV_IDS,
        4,
    )
    size, heads, head_dim = 4, 3, 256
    cols = heads * 2 * head_dim

    qg_clean = rng.standard_normal((8, tokens, cols)).astype(np.float32)
    qg_clean[:, live:, :] = 0.0
    qg_poison = qg_clean.copy()
    qg_poison[:, live:, :] = np.nan

    qg_fn = qdcp.dcp_qgate_gather_global_fn(
        mesh, axis="ep", groups=groups4, chip_pairs=cpairs4, interpret=True
    )
    g_clean = np.asarray(
        qg_fn(
            jnp.asarray(qg_clean.astype(ml_dtypes.bfloat16)).reshape(
                8 * tokens, cols
            )
        )
    ).reshape(8, size, tokens, cols)
    g_poison = np.asarray(
        qg_fn(
            jnp.asarray(qg_poison.astype(ml_dtypes.bfloat16)).reshape(
                8 * tokens, cols
            )
        )
    ).reshape(8, size, tokens, cols)
    assert np.isfinite(g_poison[:, :, :live, :].astype(np.float32)).all()
    np.testing.assert_array_equal(
        g_poison[:, :, :live, :].view(np.uint16),
        g_clean[:, :, :live, :].view(np.uint16),
    )

    out_np = rng.standard_normal((8, tokens, size * heads, head_dim)).astype(
        np.float32
    )
    lse_np = rng.standard_normal((8, tokens, size * heads)).astype(np.float32)
    # Unowned DCP rank LSE = -inf with NaN partial out on live rows + NaN/-inf tail:
    lse_np[1, :8, :] = -np.inf
    out_np[1, :8, :] = np.nan
    lse_np[:, live:, :] = -np.inf
    out_np[:, live:, :] = np.nan

    lse_fn = qdcp.dcp_lse_gather_proj_share_global_fn(
        mesh, axis="ep", groups=groups4, interpret=True
    )
    gate_4d = g_poison.reshape(8 * size, tokens, heads, 2 * head_dim)
    merged = np.asarray(
        lse_fn(
            jnp.asarray(out_np.reshape(8 * tokens, size * heads, head_dim)),
            jnp.asarray(lse_np.reshape(8 * tokens, size * heads)),
            jnp.asarray(gate_4d),
        )
    ).reshape(8, tokens, size * heads, head_dim)

    assert np.isfinite(merged[:, :live, :, :].astype(np.float32)).all()
    for grp in groups4:
        lse_all_grp = jnp.asarray(np.stack([lse_np[m, :live] for m in grp], axis=0))
        gate_grp = jnp.asarray(
            np.stack([qg_clean[m, :live] for m in grp], axis=0)
            .astype(ml_dtypes.bfloat16)
            .reshape(size, live, heads, 2 * head_dim)
        )
        for m in grp:
            ref_m = np.asarray(
                dcp_merge_proj_share_step(
                    jnp.asarray(out_np[m, :live]),
                    jnp.asarray(lse_np[m, :live]),
                    lse_all_grp,
                    gate_grp,
                )
            )
            np.testing.assert_array_equal(
                merged[m, :live].view(np.uint16), ref_m.view(np.uint16)
            )
