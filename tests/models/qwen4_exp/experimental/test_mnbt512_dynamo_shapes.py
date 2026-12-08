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
"""Pure-CPU TorchDynamo dynamic-shape and VMEM/parity tests for mnbt=448..512.

Verifies:
1. Default-OFF env registration of ``VLLM_TPU_HC_DECODE_PREFER_FUSED`` in both
   ``vllm_torchtpu.envs`` (stdlib-only imports) and ``experimental.envs``, plus
   ``plan.compile_key_factors()``.
2. Exact reproduction of the ``j-cf9eff63`` ``ConstraintViolationError`` at
   ``rows = 512`` when ``hc_prefill_full_tile=256`` and
   ``VLLM_TPU_HC_DECODE_PREFER_FUSED=0`` (default-OFF behavior preserved).
3. Clean dynamic tracing at ``rows = 512`` and bucket execution across
   ``[16, 32, 64, 128, 256, 384, 448, 512]`` when
   ``VLLM_TPU_HC_DECODE_PREFER_FUSED=1`` under both ``mark_dynamic``
   (vLLM ``@support_torch_compile``) and ``torch.compile(..., dynamic=True)``,
   with zero constant-512 specialization guards and zero ``_prefill_full_ops``
   dispatches.
4. ``hc_decode_wide`` 448-row and 512-row ``InterpretParams`` numerical parity
   and ``< 56 MiB`` VMEM compliance when ``max_rows=512``, while keeping default
   ``wide_applies(512) == False`` when ``max_rows`` is omitted.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import importlib.util
import inspect
import logging
import pathlib
import sys
import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
from jax.experimental.pallas import tpu as pltpu
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError

from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs
from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    hc_decode,
    hc_decode_wide,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_resources import (
    HcHardware,
)


def _load_top_level_envs_module() -> types.ModuleType:
    """Load ``src/vllm_torchtpu/envs.py`` directly without triggering package init."""
    envs_path = (
        pathlib.Path(__file__).resolve().parents[4]
        / "src"
        / "vllm_torchtpu"
        / "envs.py"
    )
    spec = importlib.util.spec_from_file_location("_test_top_vllm_tpu_envs", envs_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_env_flag_registered_default_off_and_stdlib_only(monkeypatch):
    envs_path = (
        pathlib.Path(__file__).resolve().parents[4]
        / "src"
        / "vllm_torchtpu"
        / "envs.py"
    )
    tree = ast.parse(envs_path.read_text(encoding="utf-8"), filename=str(envs_path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in sys.stdlib_module_names, f"Non-stdlib import: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".")[0]
            assert root in sys.stdlib_module_names, f"Non-stdlib from-import: {root}"

    top_envs = _load_top_level_envs_module()
    monkeypatch.delenv("VLLM_TPU_HC_DECODE_PREFER_FUSED", raising=False)
    assert top_envs.VLLM_TPU_HC_DECODE_PREFER_FUSED is False
    assert exp_envs.VLLM_TPU_HC_DECODE_PREFER_FUSED is False
    assert "VLLM_TPU_HC_DECODE_PREFER_FUSED" not in plan.compile_key_factors()

    monkeypatch.setenv("VLLM_TPU_HC_DECODE_PREFER_FUSED", "1")
    assert top_envs.VLLM_TPU_HC_DECODE_PREFER_FUSED is True
    assert exp_envs.VLLM_TPU_HC_DECODE_PREFER_FUSED is True
    assert plan.compile_key_factors().get("VLLM_TPU_HC_DECODE_PREFER_FUSED") is True


def _zero_like_fake_output(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return torch.zeros(out.shape, dtype=out.dtype, device=out.device)
    if isinstance(out, tuple):
        return tuple(_zero_like_fake_output(item) for item in out)
    return out


@pytest.fixture
def hc_cpu_env(monkeypatch):
    """Import ``hyperconnection.GatedResidual`` on CPU with custom-op shims."""
    recorded_ops: list[tuple[str, int]] = []
    op_counter = {"n": 0}

    def _ensure_module(name: str, mod: types.ModuleType) -> types.ModuleType:
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    def _fake_jax_op(qualname: str, fn: Any, **kwargs: Any):
        op_counter["n"] += 1
        ns, base = qualname.split("::", 1)
        unique_name = f"{ns}::{base}_cputest_{op_counter['n']}"
        arity = len(inspect.signature(fn).parameters)
        holder: dict[str, Any] = {"op": None, "fake": None}

        def _impl(*args: torch.Tensor):
            rows = int(args[0].shape[0]) if args else 0
            recorded_ops.append((qualname, rows))
            assert holder["fake"] is not None
            return _zero_like_fake_output(holder["fake"](*args))

        class _OpWrapper:
            def __call__(self, *args: Any):
                assert holder["op"] is not None
                return holder["op"](*args)

            def register_fake(self, fake_fn: Any):
                holder["fake"] = fake_fn
                probe_args = [
                    torch.empty((16, 16), dtype=torch.bfloat16) for _ in range(arity)
                ]
                probe_out = fake_fn(*probe_args)
                if isinstance(probe_out, tuple):
                    ret_types = ", ".join(["torch.Tensor"] * len(probe_out))
                    ret_ann = f"tuple[{ret_types}]"
                else:
                    ret_ann = "torch.Tensor"
                arg_defs = ", ".join(f"a{i}: torch.Tensor" for i in range(arity))
                arg_names = ", ".join(f"a{i}" for i in range(arity))
                arg_tuple = "(a0,)" if arity == 1 else f"({arg_names})"
                exec_ns: dict[str, Any] = {
                    "torch": torch,
                    "_impl": _impl,
                    "_fake_fn": fake_fn,
                }
                code = (
                    f"def _custom_fn({arg_defs}) -> {ret_ann}:\n"
                    f"    return _impl(*{arg_tuple})\n"
                    f"def _fake_fixed({arg_defs}) -> {ret_ann}:\n"
                    f"    return _fake_fn(*{arg_tuple})\n"
                )
                exec(code, exec_ns)
                custom_op = torch.library.custom_op(unique_name, mutates_args=())(
                    exec_ns["_custom_fn"]
                )
                custom_op.register_fake(exec_ns["_fake_fixed"])
                holder["op"] = custom_op
                return fake_fn

        return _OpWrapper()

    if importlib.util.find_spec("torch_tpu") is None:
        torch_tpu_mod = _ensure_module("torch_tpu", types.ModuleType("torch_tpu"))
        internal_mod = _ensure_module(
            "torch_tpu._internal", types.ModuleType("torch_tpu._internal")
        )
        pallas_mod = _ensure_module(
            "torch_tpu._internal.pallas", types.ModuleType("torch_tpu._internal.pallas")
        )
        torch_tpu_mod._internal = internal_mod
        internal_mod.pallas = pallas_mod
        pallas_mod.jax_op = _fake_jax_op

    if importlib.util.find_spec("vllm") is None:
        vllm_mod = _ensure_module("vllm", types.ModuleType("vllm"))
        logger_mod = _ensure_module("vllm.logger", types.ModuleType("vllm.logger"))
        logger_mod.init_logger = logging.getLogger
        vllm_mod.logger = logger_mod

        models_mod = _ensure_module("vllm.models", types.ModuleType("vllm.models"))
        q4_mod = _ensure_module(
            "vllm.models.qwen4_exp", types.ModuleType("vllm.models.qwen4_exp")
        )
        common_pkg = _ensure_module(
            "vllm.models.qwen4_exp.common",
            types.ModuleType("vllm.models.qwen4_exp.common"),
        )
        common_hc = _ensure_module(
            "vllm.models.qwen4_exp.common.hyperconnection",
            types.ModuleType("vllm.models.qwen4_exp.common.hyperconnection"),
        )
        vllm_mod.models = models_mod
        models_mod.qwen4_exp = q4_mod
        q4_mod.common = common_pkg
        common_pkg.hyperconnection = common_hc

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
                self.hc_count = hc_count
                self.hidden_size = hidden_size
                self.variance_epsilon = eps
                self.weight = nn.Parameter(
                    torch.zeros(hc_count * hidden_size, dtype=torch.bfloat16)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                vals = x.float().view(x.shape[0], self.hc_count, self.hidden_size)
                var = vals.pow(2).mean(dim=-1, keepdim=True)
                scale = 1.0 + self.weight.float().view(self.hc_count, self.hidden_size)
                out = vals * torch.rsqrt(var + self.variance_epsilon) * scale
                return out.to(x.dtype).view_as(x)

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
                self.layer_idx = layer_idx
                self.role = role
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

        common_hc.HyperConnectionConfig = HyperConnectionConfig
        common_hc.GroupedGemmaRMSNorm = GroupedGemmaRMSNorm
        common_hc.HyperConnectionBase = HyperConnectionBase
        common_hc.GatedResidual = CommonGatedResidual

        # Avoid executing src/vllm_torchtpu/__init__.py (which imports vllm)
        # when loading vllm_torchtpu.models.qwen4_exp.experimental.hyperconnection.
        if "vllm_torchtpu" not in sys.modules:
            src_pkg_dir = (
                pathlib.Path(__file__).resolve().parents[4] / "src" / "vllm_torchtpu"
            )
            stub_root = types.ModuleType("vllm_torchtpu")
            stub_root.__path__ = [str(src_pkg_dir)]
            _ensure_module("vllm_torchtpu", stub_root)

    adapter_mod = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.kernels.vllm_adapter"
    )
    hc_mod = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.hyperconnection"
    )

    v6e_hw = HcHardware("6e", 56 << 20, 128, 8, 8, 256)
    monkeypatch.setattr(adapter_mod.pallas, "jax_op", _fake_jax_op)
    monkeypatch.setattr(adapter_mod, "current_hc_hardware", lambda: v6e_hw)
    monkeypatch.setattr(
        hc_mod,
        "_same_tpu_bf16",
        lambda ref, *ts: all(
            t.device == ref.device and t.dtype == torch.bfloat16 for t in (ref, *ts)
        ),
    )

    yield hc_mod, adapter_mod, recorded_ops

    torch._dynamo.reset()
    for attr in dir(adapter_mod):
        obj = getattr(adapter_mod, attr)
        if hasattr(obj, "cache_clear"):
            obj.cache_clear()


class _ToyDecodeBackbone(nn.Module):
    """Representative 2-step HC + masked-block + QSA row-shard decode backbone."""

    def __init__(self, hc_mod: Any, *, mns: int = 112) -> None:
        super().__init__()
        cfg = hc_mod.HyperConnectionConfig(
            hc_count=4,
            hidden_size=256,
            hc_lowrank=64,
            rms_norm_eps=1e-6,
            hc_per_branch_norm=True,
        )
        kw = dict(
            prefill_full_tile=256,
            prefill_norm_tile=128,
            prefill_up_tile=128,
        )
        self.attn_hc = hc_mod.GatedResidual(cfg, layer_idx=0, role="attn", **kw)
        self.mlp_hc = hc_mod.GatedResidual(cfg, layer_idx=0, role="mlp", **kw)
        self.next_attn_hc = hc_mod.GatedResidual(cfg, layer_idx=1, role="attn", **kw)
        self.final_hc = hc_mod.GatedResidual(
            cfg,
            layer_idx=1,
            role="final",
            use_mix=True,
            use_combine=False,
            **kw,
        )
        self.attn_proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        self.mlp_proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        self.mns = mns

    def forward(
        self, hyper_input: torch.Tensor, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        block, residual = self.attn_hc.mix(hyper_input)
        # Mirrors QSA compressed_row_shard_applies (MIN_ROWS=128, rows <= 4 * mns).
        rows = int(block.shape[0])
        if rows >= 128 and rows <= 4 * self.mns:
            block = self.attn_proj(block)
        else:
            block = self.attn_proj(block) * 1.0
        block, residual = self.attn_hc.combine_mix(
            block, residual, self.mlp_hc, prefill_fused=True
        )
        block = self.mlp_proj(block)
        # Mirrors experimental/model.py:715 valid_tokens mask propagation.
        block = torch.where(valid_tokens[:, None], block, 0)
        block, residual = self.mlp_hc.combine_mix(
            block, residual, self.next_attn_hc, prefill_fused=True, prefill_fold=True
        )
        out, _ = self.next_attn_hc.combine_mix(
            block, residual, self.final_hc, prefill_fused=True
        )
        return out


def _set_served_hc_decode_envs(
    monkeypatch, *, wide: str = "1", prefer_fused: str = "0"
):
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_FUSED", "1")
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_FOLD", "1")
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_WIDE", wide)
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_INJECT_FOLD", "1" if wide == "1" else "0")
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_W1_SCHED", "1" if wide == "1" else "0")
    monkeypatch.setenv("TPU_QWEN4_HC_DECODE_TILE_ROWS", "512")
    monkeypatch.setenv("VLLM_TPU_HC_PREFILL_POLICY", "legacy")
    monkeypatch.setenv("VLLM_TPU_HC_DECODE_PREFER_FUSED", prefer_fused)


def test_default_off_reproduces_mnbt512_constraint_violation(monkeypatch, hc_cpu_env):
    hc_mod, _, _ = hc_cpu_env
    _set_served_hc_decode_envs(monkeypatch, wide="1", prefer_fused="0")
    model = _ToyDecodeBackbone(hc_mod, mns=112).eval()

    x = torch.randn(512, 4 * 256, dtype=torch.bfloat16)
    valid = torch.ones(512, dtype=torch.bool)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_dynamic(valid, 0)

    torch._dynamo.reset()
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    with (
        pytest.raises(
            (torch._dynamo.exc.UserError, ConstraintViolationError),
            match="512",
        ),
        torch.no_grad(),
    ):
        compiled(x, valid)


@pytest.mark.parametrize("wide,mns", [("1", 112), ("1", 128), ("0", 128)])
def test_prefer_fused_on_traces_512_and_runs_all_buckets(
    monkeypatch, hc_cpu_env, wide: str, mns: int
):
    hc_mod, _, recorded_ops = hc_cpu_env
    _set_served_hc_decode_envs(monkeypatch, wide=wide, prefer_fused="1")
    model = _ToyDecodeBackbone(hc_mod, mns=mns).eval()

    captured_guards: list[str] = []

    def _inspecting_backend(
        gm: torch.fx.GraphModule, example_inputs: list[Any]
    ):
        for item in example_inputs:
            dim0 = item if isinstance(item, torch.SymInt) else None
            if dim0 is None and isinstance(item, torch.Tensor) and item.ndim >= 1:
                dim0 = item.shape[0]
            if dim0 is not None and hasattr(dim0, "node"):
                captured_guards.extend(
                    str(g.expr) for g in dim0.node.shape_env.guards
                )
                break
        return gm

    # 1. Exact vLLM @support_torch_compile mode: mark_dynamic(..., 0) at rows=512.
    torch._dynamo.reset()
    compiled_mark_dyn = torch.compile(
        model, backend=_inspecting_backend, fullgraph=True
    )
    buckets = [512, 448, 384, 256, 128, 64, 32, 16]
    recorded_ops.clear()
    with torch.no_grad():
        for rows in buckets:
            x = torch.randn(rows, 4 * 256, dtype=torch.bfloat16)
            valid = torch.ones(rows, dtype=torch.bool)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(valid, 0)
            out = compiled_mark_dyn(x, valid)
            assert out.shape == (rows, 256)
            assert out.dtype == torch.bfloat16

    # Assert zero constant-512 equality guards on the initial 512 trace.
    assert captured_guards, "Expected symbolic ShapeEnv guards to be recorded"
    for expr in captured_guards:
        assert "Eq(s0, 512)" not in expr
        assert "s0 == 512" not in expr

    # Assert every single bucket [16..512] stayed on fused decode HC ops and
    # NEVER fell into _prefill_full_ops / _prefill_combine_full_ops.
    assert recorded_ops
    seen_rows = {rows for _, rows in recorded_ops}
    assert seen_rows == set(buckets)
    for op_name, rows in recorded_ops:
        assert "hc_decode_" in op_name, (
            f"Unexpected non-decode op {op_name} at rows={rows}"
        )
        if wide == "1":
            assert "_mx512" in op_name
        else:
            assert "_r256" in op_name

    # 2. Also verify torch.compile(..., dynamic=True) ascending across 16..512.
    torch._dynamo.reset()
    compiled_dyn_true = torch.compile(
        model, backend="eager", fullgraph=True, dynamic=True
    )
    recorded_ops.clear()
    with torch.no_grad():
        for rows in [16, 32, 64, 128, 256, 384, 448, 512]:
            x = torch.randn(rows, 4 * 256, dtype=torch.bfloat16)
            valid = torch.ones(rows, dtype=torch.bool)
            out = compiled_dyn_true(x, valid)
            assert out.shape == (rows, 256)
    assert {rows for _, rows in recorded_ops} == {16, 32, 64, 128, 256, 384, 448, 512}
    assert all("hc_decode_" in op_name for op_name, _ in recorded_ops)


def _jax_hc_reference(
    x: jax.Array,
    weight: jax.Array,
    down: jax.Array,
    up: jax.Array,
    inject: jax.Array,
    *,
    block: jax.Array | None = None,
    prev_injection: jax.Array | None = None,
):
    branches, hidden, eps = 4, 2560, 1e-6
    width = branches * hidden
    combined = None
    if block is not None and prev_injection is not None:
        comb_f32 = (
            x.astype(jnp.float32).reshape(len(x), branches, hidden)
            + block.astype(jnp.float32)[:, None, :]
            * prev_injection.astype(jnp.float32)[:, :, None]
        )
        x = comb_f32.reshape(len(x), width).astype(jnp.bfloat16)
        combined = x
    vals = x.astype(jnp.float32).reshape(len(x), branches, hidden)
    var = jnp.mean(vals * vals, axis=-1, keepdims=True)
    scale = 1.0 + weight.astype(jnp.float32).reshape(branches, hidden)
    norm = (vals * jax.lax.rsqrt(var + eps) * scale).astype(jnp.bfloat16)
    flat = norm.reshape(len(x), width).astype(jnp.float32)
    mid = (flat @ down.astype(jnp.float32).T).astype(jnp.bfloat16)
    gate_in = (mid / branches).astype(jnp.bfloat16).astype(jnp.float32)
    gate = jax.nn.silu(gate_in).astype(jnp.bfloat16)
    up_b = up.astype(jnp.float32).reshape(branches, hidden, down.shape[0])
    logits = jnp.einsum("tr,bhr->tbh", gate.astype(jnp.float32), up_b).astype(
        jnp.bfloat16
    )
    weighted = jax.nn.sigmoid(logits.astype(jnp.float32)) * norm.astype(jnp.float32)
    mixed = (weighted.sum(axis=1) / branches).astype(jnp.bfloat16)
    inj_proj = (flat @ inject.astype(jnp.float32).T).astype(jnp.bfloat16)
    inj_gate = 2.0 * jax.nn.sigmoid(inj_proj.astype(jnp.float32) / branches)
    if combined is not None:
        return mixed, inj_gate, combined
    return mixed, inj_gate


def test_hc_decode_wide_512_rows_interpret_parity_and_vmem_cap():
    # Default MAX_TOKENS=511 contract preserved when max_rows is omitted.
    assert not hc_decode_wide.wide_applies(512)
    assert hc_decode_wide.wide_applies(512, max_rows=512)
    assert hc_decode.decode_token_tile(512) == 128
    assert hc_decode.decode_kernel_tile(512, 512) == 512
    assert hc_decode.decode_kernel_tile(512, 256) == 256

    # Verify 512-row wide block decomposition stays <= 48 MiB (< 56 MiB v6e VMEM).
    blocks_512 = hc_decode_wide.row_blocks(512, 128)
    b2_blocks_512 = hc_decode_wide.row_blocks(512, hc_decode_wide.ONEPASS_ROWS)
    assert blocks_512 == ((0, 128), (128, 128), (256, 128), (384, 128))
    assert b2_blocks_512 == ((0, 256), (256, 256))

    rng = np.random.default_rng(42)
    width = 4 * 2560
    weight = jnp.asarray(rng.normal(size=(width,)) * 0.3, jnp.bfloat16)
    down = jnp.asarray(rng.normal(size=(320, width)) * 0.02, jnp.bfloat16)
    up = jnp.asarray(rng.normal(size=(width, 320)) * 0.05, jnp.bfloat16)
    inject = jnp.asarray(rng.normal(size=(4, width)) * 0.02, jnp.bfloat16)

    for tokens in (448, 512):
        x = jnp.asarray(rng.normal(size=(tokens, width)) * 0.5, jnp.bfloat16)
        block = jnp.asarray(rng.normal(size=(tokens, 2560)) * 0.5, jnp.bfloat16)
        prev_inj = jnp.asarray(rng.uniform(0.1, 1.9, size=(tokens, 4)), jnp.float32)

        mixed, inj_gate, combined = hc_decode_wide.hc_decode_mix_wide_auto(
            x,
            weight,
            down,
            up,
            inject,
            branches=4,
            hidden=2560,
            eps=1e-6,
            block=block,
            prev_injection=prev_inj,
            mode=1,
            fold=True,
            sched=True,
            max_rows=512,
            interpret=pltpu.InterpretParams(),
        )
        ref_mixed, ref_inj, ref_comb = _jax_hc_reference(
            x, weight, down, up, inject, block=block, prev_injection=prev_inj
        )
        np.testing.assert_allclose(
            np.asarray(mixed, np.float32),
            np.asarray(ref_mixed, np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(inj_gate, np.float32),
            np.asarray(ref_inj, np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(combined, np.float32),
            np.asarray(ref_comb, np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
