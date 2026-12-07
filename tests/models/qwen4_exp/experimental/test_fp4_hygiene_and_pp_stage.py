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
"""Pure-Python / CPU unit tests for FP4 accuracy-gate unblocking, hygiene, and PP>1.

Covers all 4 blockers without requiring TPU/torch/jax wheels:
1. Arm A (`QWEN4_EXP_MOE_FP4=1`) B<=16 wholestep VMEM ring trim (`wholestep_tiles`).
2. Arm B (`VLLM_TPU_FP4_DECODE_EXPERTS=1`) `expert_views.py` per-channel idempotency.
3. Arm B prefill FP4 crash (`adaptive_fused_moe/vllm_adapter.py`, `moe_decode.py`,
   `expert_views.py` 2D scale refresh, `nonep_moe/fused_moe_gmm.py`).
4. `VLLM_TPU_FP4_DECODE_EXPERTS` `envs.py` hygiene and PP>1 stage iteration
   (`model.py:944` + `cache.py:295`).
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.env_validation import find_unread_env_vars

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src" / "vllm_torchtpu"


# ---------------------------------------------------------------------------
# 1. VLLM_TPU_FP4_DECODE_EXPERTS registration & default-OFF hygiene
# ---------------------------------------------------------------------------


def test_fp4_decode_experts_registered_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_FP4_DECODE_EXPERTS", raising=False)
    assert "VLLM_TPU_FP4_DECODE_EXPERTS" in envs.environment_variables
    assert envs.VLLM_TPU_FP4_DECODE_EXPERTS is False

    monkeypatch.setenv("VLLM_TPU_FP4_DECODE_EXPERTS", "")
    assert envs.VLLM_TPU_FP4_DECODE_EXPERTS is False

    monkeypatch.setenv("VLLM_TPU_FP4_DECODE_EXPERTS", "0")
    assert envs.VLLM_TPU_FP4_DECODE_EXPERTS is False

    monkeypatch.setenv("VLLM_TPU_FP4_DECODE_EXPERTS", "1")
    assert envs.VLLM_TPU_FP4_DECODE_EXPERTS is True

    monkeypatch.setenv("VLLM_TPU_FP4_DECODE_EXPERTS", "true")
    assert envs.VLLM_TPU_FP4_DECODE_EXPERTS is True

    monkeypatch.setenv("VLLM_TPU_FP4_DECODE_EXPERTS", "invalid_fp4_val")
    with pytest.raises(ValueError, match="VLLM_TPU_FP4_DECODE_EXPERTS"):
        _ = envs.VLLM_TPU_FP4_DECODE_EXPERTS


def test_fp4_decode_experts_recognized_by_env_validation():
    unread = find_unread_env_vars(
        ["VLLM_TPU_FP4_DECODE_EXPERTS"],
        set(envs.environment_variables),
        set(),
    )
    assert unread == []


def test_no_raw_os_environ_reads_for_fp4_decode_experts():
    for rel in (
        "compilation/tpu_compiler.py",
        "megakernel/core/dma/pool_alias.py",
        "models/qwen4_exp/experimental/moe_decode.py",
    ):
        text = (SRC_ROOT / rel).read_text()
        assert 'os.environ.get("VLLM_TPU_FP4_DECODE_EXPERTS"' not in text, rel
        assert "os.environ.get(FP4_EXPERTS_ENV" not in text, rel


# ---------------------------------------------------------------------------
# Minimal stub helpers
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Minimal tensor stub supporting numpy values or shape-only metadata."""

    _next_ptr = 1000

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str,
        ptr: int | None = None,
        array: np.ndarray | None = None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        if ptr is None:
            _FakeTensor._next_ptr += 1
            ptr = _FakeTensor._next_ptr
        self._ptr = ptr
        self.data = self
        self._array = array

    @classmethod
    def from_numpy(cls, arr: np.ndarray, dtype: str = "float32") -> _FakeTensor:
        return cls(arr.shape, dtype, array=np.array(arr, copy=True))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return self._ptr

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.shape, "float32", ptr=self._ptr, array=self._array)

    def squeeze(self, dim: int) -> _FakeTensor:
        s = list(self.shape)
        assert s[dim] == 1, f"cannot squeeze dim {dim} of {self.shape}"
        s.pop(dim)
        arr = None if self._array is None else np.squeeze(self._array, axis=dim)
        return _FakeTensor(tuple(s), self.dtype, ptr=self._ptr, array=arr)

    def reshape(self, *shape: int) -> _FakeTensor:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        prod = 1
        for d in shape:
            prod *= int(d)
        assert prod == self.numel(), f"cannot reshape {self.shape} to {shape}"
        arr = None if self._array is None else self._array.reshape(tuple(shape))
        return _FakeTensor(tuple(shape), self.dtype, ptr=self._ptr, array=arr)

    def view(self, *shape: int) -> _FakeTensor:
        return self.reshape(*shape)

    def contiguous(self) -> _FakeTensor:
        return self

    def unsqueeze(self, dim: int) -> _FakeTensor:
        s = list(self.shape)
        s.insert(dim, 1)
        arr = None if self._array is None else np.expand_dims(self._array, axis=dim)
        return _FakeTensor(tuple(s), self.dtype, ptr=self._ptr, array=arr)


def _install_fake_jax(monkeypatch):
    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float4_e2m1fn = "jnp.float4_e2m1fn"
    fake_jnp.float8_e4m3fn = "jnp.float8_e4m3fn"
    fake_jnp.float32 = "jnp.float32"
    fake_jnp.bfloat16 = "jnp.bfloat16"
    fake_jnp.int32 = "jnp.int32"
    fake_jnp.ndarray = object
    fake_jnp.expand_dims = lambda a, axis: SimpleNamespace(
        shape=(*a.shape[:axis], 1, *a.shape[axis:]),
        ndim=len(a.shape) + 1,
        dtype=a.dtype,
    )

    class _FakeDType:
        def __init__(self, x):
            self.name = str(x)

    fake_jnp.dtype = _FakeDType
    fake_jax.Array = object
    fake_jax.numpy = fake_jnp
    fake_jax.jit = lambda fn=None, *_a, **_kw: fn if callable(fn) else (lambda f: f)

    fake_pltpu = types.ModuleType("jax.experimental.pallas.tpu")
    fake_pltpu.get_tpu_info = lambda: SimpleNamespace(get_sublane_tiling=lambda _dt: 16)
    fake_jax_exp = types.ModuleType("jax.experimental")
    fake_pallas = types.ModuleType("jax.experimental.pallas")
    fake_pallas.tpu = fake_pltpu
    fake_jax_exp.pallas = fake_pallas
    fake_jax.experimental = fake_jax_exp

    fake_sharding = types.ModuleType("jax.sharding")
    fake_sharding.Mesh = object
    fake_sharding.PartitionSpec = lambda *args: tuple(args)
    fake_jax.sharding = fake_sharding

    for name, mod in {
        "jax": fake_jax,
        "jax.numpy": fake_jnp,
        "jax.experimental": fake_jax_exp,
        "jax.experimental.pallas": fake_pallas,
        "jax.experimental.pallas.tpu": fake_pltpu,
        "jax.sharding": fake_sharding,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return fake_jnp


def _load_module_at(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(module_name, SRC_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 2. Fix 1: Arm A (QWEN4_EXP_MOE_FP4=1) B<=16 wholestep VMEM OOM ring trim
# ---------------------------------------------------------------------------


def _load_wholestep_call_with_stubs(monkeypatch, fp4_enabled: bool):
    fake_jnp = _install_fake_jax(monkeypatch)
    fake_jax = sys.modules["jax"]
    fake_jax.sharding.PartitionSpec = lambda *args: tuple(args)

    # Ensure core package hierarchy exists cleanly without importing TPU libs.
    fake_exec_spec_mod = types.ModuleType("vllm_torchtpu.megakernel.core.exec_spec")
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class _Tiles:
        nbe: int = 12
        nbd: int = 10
        hier: int = 2
        rel_fetch: bool = False
        scratch_alias: bool = False
        vmem_mib: int = 62
        modules: dict = dataclasses.field(default_factory=dict)

        def with_modules(self, m):
            merged = dict(self.modules)
            merged.update(m)
            return dataclasses.replace(self, modules=merged)

    @dataclasses.dataclass(frozen=True)
    class _ExecSpec:
        R: int
        B: int
        T: int
        ctx: int
        tiles: _Tiles
        interpret: bool = False

    fake_exec_spec_mod.Tiles = _Tiles
    fake_exec_spec_mod.ExecSpec = _ExecSpec

    fake_ops = types.ModuleType("vllm_torchtpu.megakernel.core.ops")
    fake_ops.BF16 = "bf16"
    fake_ops.F32 = "f32"

    exp_mk_pkg = "vllm_torchtpu.models.qwen4_exp.experimental.megakernel"
    fake_mk_envs = types.ModuleType(f"{exp_mk_pkg}.envs")
    fake_mk_envs.VLLM_TPU_MK_RINGS = ""
    fake_mk_envs.VLLM_TPU_MK_RING_S1 = ""
    fake_mk_envs.VLLM_TPU_MK_GDN_INK = "0"
    fake_mk_envs.VLLM_TPU_MK_GDN_HM = False
    fake_mk_envs.VLLM_TPU_MK_AR_HIER_SMALL = False
    fake_mk_envs.VLLM_TPU_MK_HIER = ""
    fake_mk_envs.VLLM_TPU_MK_WHOLE_DCP_TRIM_NBE = False
    fake_mk_envs.VLLM_TPU_MK_ROW_BUCKET = False
    fake_mk_envs.VLLM_TPU_MK_HC_MOE_FUSED = False
    fake_mk_envs.VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC = False
    fake_mk_envs.VLLM_TPU_MK_REL_FETCH_LARGE = False
    fake_mk_envs.VLLM_TPU_MK_SCRATCH_ALIAS = False
    fake_mk_envs.VLLM_TPU_MK_VMEM_CUTS = ""
    fake_mk_envs.VLLM_TPU_MK_VMEM_CUT_ROWS = 999999
    fake_mk_envs.VLLM_TPU_MK_GDN_META_DEDUP = False
    fake_mk_envs.VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS = 0
    fake_mk_envs.VLLM_TPU_MK_QSA_WRITE_ALL = False

    fake_compat = types.ModuleType(f"{exp_mk_pkg}._core_compat")
    fake_compat.HIER_AR2D = 4
    fake_compat.HIER_EXACT_WIDTH = 5
    fake_compat.moe_skip_pad = lambda ex: False
    fake_compat.replace_tiles = lambda t, **kw: dataclasses.replace(t, **kw)
    fake_compat.with_moe_tunables = lambda t, **kw: t

    fake_q38_step = types.ModuleType(f"{exp_mk_pkg}.models.qwen38_step")
    fake_q38_step.make_flat_segment_step = lambda *a, **kw: None

    state_fp4 = {"enabled": fp4_enabled}
    fake_q38 = types.ModuleType(f"{exp_mk_pkg}.models.qwen38")
    fake_q38.moe_weight_dtypes = lambda: (
        {"e13": "fp4", "e2": "fp4"} if state_fp4["enabled"] else None
    )

    fake_wholestep_qsa = types.ModuleType(f"{exp_mk_pkg}.wholestep.qsa_full")
    fake_wholestep_qsa.KV_NEW = "kv_new"
    fake_wholestep_qsac = types.ModuleType(f"{exp_mk_pkg}.wholestep.qsa_full_c")
    fake_wholestep_qsac.CK_NEW = "ck_new"
    fake_wholestep_qsac.IR_NEW = "ir_new"
    fake_wholestep_qsac.KR_NEW = "kr_new"
    fake_wholestep_qsac.RING_NEW = "ring_new"
    fake_wholestep_qsac.UNION_STATS = "union_stats"
    fake_wholestep_spec = types.ModuleType(f"{exp_mk_pkg}.wholestep.spec")
    fake_wholestep_spec.wholestep_spec = lambda *a, **kw: None

    fake_pool_layout = types.ModuleType(
        "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
    )
    fake_pool_layout.main_kv_dcp = lambda: 1

    def _ring_depths(B):
        if B <= 16:
            return 12, 10
        if B <= 48:
            return 6, 10
        return (6, 4) if B <= 64 else (2, 3)

    def _segment_tiles(B, hier=None, rings=None):
        nbe, nbd = rings or _ring_depths(B)
        return _Tiles(nbe=nbe, nbd=nbd, hier=2 if hier is None else hier)

    rt_pkg = f"{exp_mk_pkg}.runtime"
    fake_rt_pkg = types.ModuleType(rt_pkg)
    fake_rt_pkg.__path__ = [
        str(SRC_ROOT / "models/qwen4_exp/experimental/megakernel/runtime")
    ]

    fake_live_rows = types.ModuleType(f"{rt_pkg}.qwen38_live_rows")
    fake_live_rows.live_rows_for_bucket = lambda *a, **kw: None
    fake_live_rows.live_rows_inputs = lambda *a, **kw: None

    fake_qsa_write = types.ModuleType(f"{rt_pkg}.qwen38_qsa_write_all")
    fake_qsa_write.kernel_values_from_outputs = lambda *a, **kw: None
    fake_qsa_write.qsa_write_kval_enabled = lambda: False

    fake_scatter = types.ModuleType(f"{rt_pkg}.qwen38_scatter")
    fake_scatter.scatter_gdn_ckpts_fast = lambda *a, **kw: None

    fake_seg = types.ModuleType(f"{rt_pkg}.qwen38_segment_call")
    fake_seg.GDN_META = 5
    fake_seg.GDN_SHARED = 3
    fake_seg.T_VERIFY = 1
    fake_seg._safe_valid_rows = lambda qsl, B: qsl
    fake_seg.gdn_blocks = lambda *a, **kw: None
    fake_seg.gdn_blocks_shared = lambda *a, **kw: None
    fake_seg.ring_depths = _ring_depths
    fake_seg.segment_tiles = _segment_tiles

    fake_wscache = types.ModuleType(f"{rt_pkg}.qwen38_wholestep_cache")
    fake_wscache.QSALayerCache = object
    fake_wscache.wholestep_qsa_writes = lambda *a, **kw: None

    fake_wsinputs = types.ModuleType(f"{rt_pkg}.qwen38_wholestep_inputs")
    fake_wsinputs.idx_manager_table = lambda *a, **kw: None
    fake_wsinputs.qsa_step_inputs = lambda *a, **kw: None

    for name, mod in {
        "vllm_torchtpu.megakernel.core.exec_spec": fake_exec_spec_mod,
        "vllm_torchtpu.megakernel.core.ops": fake_ops,
        f"{exp_mk_pkg}.envs": fake_mk_envs,
        f"{exp_mk_pkg}._core_compat": fake_compat,
        f"{exp_mk_pkg}.models.qwen38_step": fake_q38_step,
        f"{exp_mk_pkg}.models.qwen38": fake_q38,
        f"{exp_mk_pkg}.wholestep.qsa_full": fake_wholestep_qsa,
        f"{exp_mk_pkg}.wholestep.qsa_full_c": fake_wholestep_qsac,
        f"{exp_mk_pkg}.wholestep.spec": fake_wholestep_spec,
        "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout": fake_pool_layout,
        rt_pkg: fake_rt_pkg,
        f"{rt_pkg}.qwen38_live_rows": fake_live_rows,
        f"{rt_pkg}.qwen38_qsa_write_all": fake_qsa_write,
        f"{rt_pkg}.qwen38_scatter": fake_scatter,
        f"{rt_pkg}.qwen38_segment_call": fake_seg,
        f"{rt_pkg}.qwen38_wholestep_cache": fake_wscache,
        f"{rt_pkg}.qwen38_wholestep_inputs": fake_wsinputs,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    wsc = _load_module_at(
        f"{rt_pkg}.qwen38_wholestep_call",
        "models/qwen4_exp/experimental/megakernel/runtime/qwen38_wholestep_call.py",
    )
    assert fake_jnp is sys.modules["jax.numpy"]
    return wsc, state_fp4, fake_mk_envs


def test_arm_a_fp4_trims_nbd_for_b_le_16_only_and_preserves_numerics(monkeypatch):
    """Arm A (`QWEN4_EXP_MOE_FP4=1`): trim `nbd` 10 -> 9 (frees 2 MiB >= +73 KiB OOM)
    for `B <= 16`, keep `B > 16` and FP8 paths unchanged, and keep VLLM_TPU_MK_RINGS
    overrides working."""
    # Verify `nbd` is classified as `"exact"` (zero numerics effect) in exec_spec.
    exec_spec_tree = ast.parse(
        (SRC_ROOT / "megakernel" / "core" / "exec_spec.py").read_text()
    )
    nbd_found = False
    for node in ast.walk(exec_spec_tree):
        if isinstance(node, ast.Dict):
            keys = [getattr(k, "value", None) for k in node.keys]
            if "nbd" in keys:
                idx = keys.index("nbd")
                assert getattr(node.values[idx], "value", None) == "exact"
                nbd_found = True
    assert nbd_found

    wsc, state_fp4, fake_mk_envs = _load_wholestep_call_with_stubs(
        monkeypatch, fp4_enabled=False
    )

    # FP8 baseline (`moe_weight_dtypes() is None`) stays untouched at (12, 10).
    for b in (1, 4, 8, 16):
        t = wsc.wholestep_tiles(b)
        assert (t.nbe, t.nbd) == (12, 10)
    assert (wsc.wholestep_tiles(32).nbe, wsc.wholestep_tiles(32).nbd) == (6, 10)
    assert (wsc.wholestep_tiles(48).nbe, wsc.wholestep_tiles(48).nbd) == (6, 4)
    assert (wsc.wholestep_tiles(64).nbe, wsc.wholestep_tiles(64).nbd) == (6, 4)
    assert (wsc.wholestep_tiles(80).nbe, wsc.wholestep_tiles(80).nbd) == (6, 3)

    # Arm A FP4 (`moe_weight_dtypes() -> {"e13": "fp4", "e2": "fp4"}`):
    # B <= 16 drops nbd by 1.
    state_fp4["enabled"] = True
    for b in (1, 4, 8, 16):
        t = wsc.wholestep_tiles(b)
        assert (t.nbe, t.nbd) == (12, 9), f"B={b} got {(t.nbe, t.nbd)}"
        # Also test max_groups > 32768 branch still trims nbe AND nbd cleanly.
        t_mg = wsc.wholestep_tiles(b, max_groups=65536)
        assert (t_mg.nbe, t_mg.nbd) == (11, 9)

    # B > 16 remains identical to FP8 baseline (e.g., B=48/64 unaffected).
    assert (wsc.wholestep_tiles(24).nbe, wsc.wholestep_tiles(24).nbd) == (6, 10)
    assert (wsc.wholestep_tiles(32).nbe, wsc.wholestep_tiles(32).nbd) == (6, 10)
    assert (wsc.wholestep_tiles(48).nbe, wsc.wholestep_tiles(48).nbd) == (6, 4)
    assert (wsc.wholestep_tiles(64).nbe, wsc.wholestep_tiles(64).nbd) == (6, 4)
    assert (wsc.wholestep_tiles(128).nbe, wsc.wholestep_tiles(128).nbd) == (6, 3)

    # Explicit VLLM_TPU_MK_RINGS override still takes precedence over FP4 trim.
    fake_mk_envs.VLLM_TPU_MK_RINGS = "8:7"
    t_override = wsc.wholestep_tiles(16)
    assert (t_override.nbe, t_override.nbd) == (8, 7)


# ---------------------------------------------------------------------------
# 3. Fix 2a & 2b: expert_views.py per-channel FP4 idempotency + 2D scale refresh
# ---------------------------------------------------------------------------


def _load_expert_views_with_stubs(monkeypatch, fp4mk_enabled: bool):
    """Load `expert_views.py` cleanly even when `torch`/`jax` are absent on CPU."""
    fake_torch = types.ModuleType("torch")
    fake_torch.float4_e2m1fn_x2 = "float4_e2m1fn_x2"
    fake_torch.float32 = "float32"
    fake_torch.float8_e4m3fn = "float8_e4m3fn"
    fake_torch.uint8 = "uint8"
    fake_torch.Tensor = _FakeTensor

    def _fake_cat(tensors, dim=-1):
        assert dim == -1
        prefix = tensors[0].shape[:-1]
        last = sum(t.shape[-1] for t in tensors)
        return _FakeTensor((*prefix, last), tensors[0].dtype)

    fake_torch.cat = _fake_cat

    class _LayoutError(ValueError):
        pass

    fake_errors = types.ModuleType("vllm_torchtpu.megakernel.core.errors")
    fake_errors.MegakernelLayoutError = _LayoutError

    fake_pool_alias = types.ModuleType("vllm_torchtpu.megakernel.core.dma.pool_alias")
    fake_pool_alias.fp4_decode_experts = lambda: fp4mk_enabled

    fake_dma = types.ModuleType("vllm_torchtpu.megakernel.core.dma")
    fake_dma.pool_alias = fake_pool_alias

    fake_exec_spec = types.ModuleType("vllm_torchtpu.megakernel.core.exec_spec")
    fake_exec_spec.ExecSpec = object

    fake_utils = types.ModuleType("vllm_torchtpu.utils")
    fake_utils.fresh_buffer = lambda t: _FakeTensor(
        t.shape,
        t.dtype,
        array=None if t._array is None else np.array(t._array, copy=True),
    )

    for name, mod in {
        "torch": fake_torch,
        "vllm_torchtpu.megakernel.core.errors": fake_errors,
        "vllm_torchtpu.megakernel.core.dma": fake_dma,
        "vllm_torchtpu.megakernel.core.dma.pool_alias": fake_pool_alias,
        "vllm_torchtpu.megakernel.core.exec_spec": fake_exec_spec,
        "vllm_torchtpu.utils": fake_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    mod = _load_module_at(
        "_test_expert_views_isolated",
        "megakernel/adapter/expert_views.py",
    )
    return mod, _LayoutError


def test_pack_expert_views_accepts_already_requantized_per_channel_fp4(monkeypatch):
    """Arm B (`VLLM_TPU_FP4_DECODE_EXPERTS=1`) after `moe_decode.arm_model` or a prior
    `pack_expert_views_layer` call leaves weights as `float4_e2m1fn_x2` with per-channel
    scales `[EW, 1, 1, N]` (`numel == EW * N`). Must succeed idempotently AND refresh
    any installed 2D channel scale buffers."""
    ev, _ = _load_expert_views_with_stubs(monkeypatch, fp4mk_enabled=True)
    ew, h, ir = 4, 256, 128
    g = SimpleNamespace(EW=lambda _r: ew, IR=lambda _r: ir, H=h)
    ex = SimpleNamespace(R=1, stack_e=False)

    new_s13 = np.full((ew, 1, 1, 2 * ir), 0.75, dtype=np.float32)
    new_s2 = np.full((ew, 1, 1, h), 1.25, dtype=np.float32)
    stale_s13_2d = np.full((ew, 2 * ir), 0.01, dtype=np.float32)
    stale_s2_2d = np.full((ew, h), 0.02, dtype=np.float32)

    experts = SimpleNamespace(
        w13_weight=_FakeTensor((ew, h, ir), "float4_e2m1fn_x2"),
        w2_weight=_FakeTensor((ew, ir, h // 2), "float4_e2m1fn_x2"),
        w13_weight_scale_inv=_FakeTensor.from_numpy(new_s13),
        w2_weight_scale_inv=_FakeTensor.from_numpy(new_s2),
        w13_channel_scale_2d=_FakeTensor.from_numpy(stale_s13_2d),
        w2_channel_scale_2d=_FakeTensor.from_numpy(stale_s2_2d),
    )
    mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))

    e13, e2, es_mk = ev.pack_expert_views_layer(mlp, g, ex, tk_e13=128, tk_e2=128)
    assert e13 is experts.w13_weight
    assert e2 is experts.w2_weight
    assert es_mk.shape == (ew, 1, 2 * ir + h)
    # 2D channel scales refreshed to match new FP4 scales, never stale FP8 (0.01/0.02).
    np.testing.assert_allclose(
        experts.w13_channel_scale_2d._array, np.full((ew, 2 * ir), 0.75)
    )
    np.testing.assert_allclose(
        experts.w2_channel_scale_2d._array, np.full((ew, h), 1.25)
    )


def test_pack_expert_views_rejects_block128_fp4_when_fp4mk_enabled(monkeypatch):
    """Enabling both `QWEN4_EXP_MOE_FP4=1` (block-128 scales `[EW, K/128, 1, N]`) and
    `VLLM_TPU_FP4_DECODE_EXPERTS=1` must fail closed with MegakernelLayoutError."""
    ev, layout_err = _load_expert_views_with_stubs(monkeypatch, fp4mk_enabled=True)
    ew, h, ir = 4, 256, 128
    g = SimpleNamespace(EW=lambda _r: ew, IR=lambda _r: ir, H=h)
    ex = SimpleNamespace(R=1, stack_e=False)
    experts = SimpleNamespace(
        w13_weight=_FakeTensor((ew, h, ir), "float4_e2m1fn_x2"),
        w2_weight=_FakeTensor((ew, ir, h // 2), "float4_e2m1fn_x2"),
        w13_weight_scale_inv=_FakeTensor((ew, h // 128, 1, 2 * ir), "float32"),
        w2_weight_scale_inv=_FakeTensor((ew, ir // 128, 1, h), "float32"),
    )
    mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))

    with pytest.raises(layout_err, match="QWEN4_EXP_MOE_FP4"):
        ev.pack_expert_views_layer(mlp, g, ex, tk_e13=128, tk_e2=128)


def test_pack_expert_views_block128_fp4_when_fp4mk_disabled(monkeypatch):
    """Arm A (`QWEN4_EXP_MOE_FP4=1` alone) returns `(es13, es2)` block-scale pair."""
    ev, _ = _load_expert_views_with_stubs(monkeypatch, fp4mk_enabled=False)
    ew, h, ir = 4, 256, 128
    g = SimpleNamespace(EW=lambda _r: ew, IR=lambda _r: ir, H=h)
    ex = SimpleNamespace(R=1, stack_e=False)
    experts = SimpleNamespace(
        w13_weight=_FakeTensor((ew, h, ir), "float4_e2m1fn_x2"),
        w2_weight=_FakeTensor((ew, ir, h // 2), "float4_e2m1fn_x2"),
        w13_weight_scale_inv=_FakeTensor((ew, h // 128, 1, 2 * ir), "float32"),
        w2_weight_scale_inv=_FakeTensor((ew, ir // 128, 1, h), "float32"),
    )
    mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))

    e13, e2, scales = ev.pack_expert_views_layer(mlp, g, ex, tk_e13=128, tk_e2=128)
    assert e13 is experts.w13_weight
    assert e2 is experts.w2_weight
    assert isinstance(scales, tuple) and len(scales) == 2
    assert scales[0].shape == (ew, h // 128, 2 * ir)
    assert scales[1].shape == (ew, ir // 128, h)


# ---------------------------------------------------------------------------
# 4. Fix 2b: adaptive_fused_moe SP/non-armed FP4 prefill + 2D scale sync + non-EP GMM
# ---------------------------------------------------------------------------


def _load_adaptive_bridge_with_stubs(monkeypatch):
    fake_jnp = _install_fake_jax(monkeypatch)

    fake_torch = types.ModuleType("torch")
    fake_torch.float4_e2m1fn_x2 = "torch.float4_e2m1fn_x2"
    fake_torch.float8_e4m3fn = "torch.float8_e4m3fn"
    fake_torch.float32 = "torch.float32"
    fake_torch.Tensor = _FakeTensor
    fake_torch.nn = SimpleNamespace(Module=object)
    fake_torch.library = SimpleNamespace(CustomOpDef=object)
    fake_torch.empty_like = lambda x: _FakeTensor(x.shape, x.dtype)

    fake_jax_op_mod = types.ModuleType("torch_tpu._internal.pallas")
    fake_torch_tpu = types.ModuleType("torch_tpu")
    fake_torch_tpu_int = types.ModuleType("torch_tpu._internal")
    fake_jax_op_mod.jax_op = lambda *a, **kw: Mock()

    fake_vllm_cfg = types.ModuleType("vllm.config")
    fake_vllm_cfg.get_current_vllm_config = lambda: SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192)
    )
    fake_vllm = types.ModuleType("vllm")

    fake_ep_mesh = types.ModuleType("vllm_torchtpu.distributed.ep_mesh")
    fake_ep_mesh.EP_AXIS_NAME = "ep"
    for fn_name in (
        "build_ep_mesh",
        "ep_mesh_index",
        "ep_rank_order",
        "ep_token_replica_groups",
    ):
        setattr(fake_ep_mesh, fn_name, lambda *a, **kw: None)

    fake_host = types.ModuleType(
        "vllm_torchtpu.kernels.experimental.adaptive_fused_moe.host"
    )
    fake_host.PACK4 = 4
    fake_host.U32_SUBLANE_TILE = 8
    fake_host.WeightFormat = lambda fmt: f"WeightFormat({fmt})"

    fake_afm_pkg = types.ModuleType(
        "vllm_torchtpu.kernels.experimental.adaptive_fused_moe"
    )
    fake_afm_pkg.host = fake_host

    fake_moe_routing = types.ModuleType("vllm_torchtpu.layers.adapter.moe_routing")
    fake_moe_routing._SIMULATION_STRATEGY = None
    fake_adapter_pkg = types.ModuleType("vllm_torchtpu.layers.adapter")
    fake_adapter_pkg.moe_routing = fake_moe_routing

    fake_logger_mod = types.ModuleType("vllm_torchtpu.logger")
    fake_logger_mod.init_logger = lambda _name: SimpleNamespace(
        info_once=lambda *a, **kw: None
    )

    fake_utils = types.ModuleType("vllm_torchtpu.utils")
    fake_utils.fresh_buffer = lambda t: _FakeTensor(
        t.shape,
        t.dtype,
        array=None if t._array is None else np.array(t._array, copy=True),
    )

    exp_pkg = "vllm_torchtpu.models.qwen4_exp.experimental"
    fake_exp_envs = types.ModuleType(f"{exp_pkg}.envs")
    fake_exp_envs.MOE_ADAPTIVE_2D_CHANNEL_SCALES = False

    afm_pkg = f"{exp_pkg}.kernels.adaptive_fused_moe"
    fake_afm_local = types.ModuleType(afm_pkg)
    fake_afm_local.__path__ = [
        str(SRC_ROOT / "models/qwen4_exp/experimental/kernels/adaptive_fused_moe")
    ]
    fake_layer_mod = types.ModuleType(f"{afm_pkg}.layer")
    fake_layer_mod.adaptive_fused_moe = lambda *a, **kw: "kernel_ok"

    for name, mod in {
        "torch": fake_torch,
        "torch_tpu": fake_torch_tpu,
        "torch_tpu._internal": fake_torch_tpu_int,
        "torch_tpu._internal.pallas": fake_jax_op_mod,
        "vllm": fake_vllm,
        "vllm.config": fake_vllm_cfg,
        "vllm_torchtpu.distributed.ep_mesh": fake_ep_mesh,
        "vllm_torchtpu.kernels.experimental.adaptive_fused_moe": fake_afm_pkg,
        "vllm_torchtpu.kernels.experimental.adaptive_fused_moe.host": fake_host,
        "vllm_torchtpu.layers.adapter": fake_adapter_pkg,
        "vllm_torchtpu.layers.adapter.moe_routing": fake_moe_routing,
        "vllm_torchtpu.logger": fake_logger_mod,
        "vllm_torchtpu.utils": fake_utils,
        f"{exp_pkg}.envs": fake_exp_envs,
        afm_pkg: fake_afm_local,
        f"{afm_pkg}.layer": fake_layer_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    bridge = _load_module_at(
        f"{afm_pkg}.vllm_adapter",
        "models/qwen4_exp/experimental/kernels/adaptive_fused_moe/vllm_adapter.py",
    )
    return bridge, fake_jnp, fake_exp_envs


def test_adaptive_sp_and_fp8_op_handles_per_channel_fp4_weights(monkeypatch):
    """Arm B (`VLLM_TPU_FP4_DECODE_EXPERTS=1`) SP prefill (`8192`) and non-armed MoE:
    1. `_build_op(..., weight_format="fp8")` widens `jnp.float4_e2m1fn` ->
       `jnp.float8_e4m3fn`, leaves `"fp4"` un-widened, and ignores Python ints in mocks.
    2. `run_adaptive_fused_moe` uses tracked `_adaptive_weight_format` so `"fp8"` ops
       squeeze per-channel `[E, 1, 1, N]` / `[E, N]` scales (NO `block_scale` crash!),
       `"fp4"` ops retain `[E, blocks, N]`, and bare `Mock()` ops keep `[E, 1, N]`.
    3. `cache_channel_scales_2d` refreshes stale FP8 `[E, N]` buffers after requant."""
    bridge, fake_jnp, fake_exp_envs = _load_adaptive_bridge_with_stubs(monkeypatch)
    kernel = Mock(return_value="afm_out")
    monkeypatch.setattr(bridge, "adaptive_fused_moe", kernel)
    monkeypatch.setattr(bridge, "_OPS", {})

    built = []

    def create(name, fn, **kwargs):
        op = Mock(return_value="op_out")
        built.append((name, fn, op))
        return op

    monkeypatch.setattr(bridge, "jax_op", create)
    mesh = object()
    fp8_op = bridge._build_op(mesh, 10, True, "silu", None, "fp8", None)
    fp4_op = bridge._build_op(mesh, 10, True, "silu", None, "fp4", 128)
    assert getattr(fp8_op, bridge._OP_WEIGHT_FORMAT_ATTR) == "fp8"
    assert getattr(fp4_op, bridge._OP_WEIGHT_FORMAT_ATTR) == "fp4"

    # Trace-time JAX lowering body inside `_build_op`:
    gate = SimpleNamespace(astype=lambda _: "gate_f32")

    class _FakeJaxArray:
        def __init__(self, dt):
            self.dtype = dt
            self.casts = []

        def astype(self, dt):
            self.casts.append(dt)
            return SimpleNamespace(dtype=dt)

    w1_j = _FakeJaxArray(fake_jnp.float4_e2m1fn)
    w2_j = _FakeJaxArray(fake_jnp.float4_e2m1fn)
    # `"fp8"` op widens float4_e2m1fn -> float8_e4m3fn before `adaptive_fused_moe`:
    assert built[0][1]("x", w1_j, w2_j, "s1", "s2", gate, "rank") == "afm_out"
    assert kernel.call_args.args[1].dtype == fake_jnp.float8_e4m3fn
    assert kernel.call_args.args[2].dtype == fake_jnp.float8_e4m3fn
    assert kernel.call_args.kwargs["weight_format"] == "WeightFormat(fp8)"

    # `"fp4"` op keeps native float4_e2m1fn untouched:
    w1_j4 = _FakeJaxArray(fake_jnp.float4_e2m1fn)
    w2_j4 = _FakeJaxArray(fake_jnp.float4_e2m1fn)
    assert built[1][1]("x", w1_j4, w2_j4, "s1", "s2", gate, "rank") == "afm_out"
    assert kernel.call_args.args[1] is w1_j4
    assert kernel.call_args.args[2] is w2_j4
    assert kernel.call_args.kwargs["weight_format"] == "WeightFormat(fp4)"

    # `"fp8"` op tolerates bare ints (matching legacy unit mocks):
    assert built[0][1](1, 2, 3, 4, 5, gate, 6) == "afm_out"

    # Runtime scale handling:
    owner_fp8 = SimpleNamespace(**{bridge.FUSED_MOE_EP_SP_OP_ATTR: fp8_op})
    w1_t = _FakeTensor((4, 256, 128), "torch.float4_e2m1fn_x2")
    w2_t = _FakeTensor((4, 128, 128), "torch.float4_e2m1fn_x2")
    s1_4d = _FakeTensor((4, 1, 1, 256), "torch.float32")
    s2_4d = _FakeTensor((4, 1, 1, 256), "torch.float32")
    bridge.run_adaptive_fused_moe(
        owner_fp8,
        None,
        w1_t,
        w2_t,
        s1_4d,
        s2_4d,
        None,
        attr=bridge.FUSED_MOE_EP_SP_OP_ATTR,
    )
    # Critical: `"fp8"` op squeezes 4D `[E, 1, 1, N]` -> 2D `[E, N]`, NOT `[E, 1, N]`!
    assert fp8_op.call_args.args[3].shape == (4, 256)
    assert fp8_op.call_args.args[4].shape == (4, 256)

    # Same op with cached 2D scales (2D channel scale path):
    s1_2d = _FakeTensor((4, 256), "torch.float32")
    s2_2d = _FakeTensor((4, 256), "torch.float32")
    bridge.run_adaptive_fused_moe(
        owner_fp8,
        None,
        w1_t,
        w2_t,
        s1_2d,
        s2_2d,
        None,
        attr=bridge.FUSED_MOE_EP_SP_OP_ATTR,
    )
    assert fp8_op.call_args.args[3].shape == (4, 256)
    assert fp8_op.call_args.args[4].shape == (4, 256)

    # `"fp4"` op preserves contraction block axis `[E, 1, N]`:
    owner_fp4 = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: fp4_op})
    bridge.run_adaptive_fused_moe(owner_fp4, None, w1_t, w2_t, s1_4d, s2_4d, None)
    assert fp4_op.call_args.args[3].shape == (4, 1, 256)
    assert fp4_op.call_args.args[4].shape == (4, 1, 256)

    # Bare legacy `Mock()` op (no `_adaptive_weight_format` str) keeps legacy behavior:
    bare_op = Mock()
    owner_mock = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: bare_op})
    bridge.run_adaptive_fused_moe(owner_mock, None, w1_t, w2_t, s1_4d, s2_4d, None)
    assert bare_op.call_args.args[3].shape == (4, 1, 256)

    # `cache_channel_scales_2d` refreshes stale FP8 2D scales even when invoked after
    # initial load (`MOE_ADAPTIVE_2D_CHANNEL_SCALES=True` or existing attrs present):
    layer = SimpleNamespace(
        w13_channel_scale_2d=_FakeTensor.from_numpy(
            np.full((4, 256), 0.01, np.float32)
        ),
        w2_channel_scale_2d=_FakeTensor.from_numpy(np.full((4, 256), 0.02, np.float32)),
    )
    fake_exp_envs.MOE_ADAPTIVE_2D_CHANNEL_SCALES = False
    new_s1 = _FakeTensor.from_numpy(np.full((4, 1, 1, 256), 0.9, np.float32))
    new_s2 = _FakeTensor.from_numpy(np.full((4, 1, 1, 256), 1.4, np.float32))
    assert bridge.cache_channel_scales_2d(layer, new_s1, new_s2) is True
    got_s1, got_s2 = bridge.runtime_channel_scales(layer, new_s1, new_s2)
    np.testing.assert_allclose(got_s1._array, np.full((4, 256), 0.9, np.float32))
    np.testing.assert_allclose(got_s2._array, np.full((4, 256), 1.4, np.float32))


def test_moe_decode_requantize_fp4_refreshes_2d_channel_scales():
    """Verify `moe_decode._requantize_fp4` calls `cache_channel_scales_2d` on `layer`
    after overwriting `w13_weight_scale_inv` / `w2_weight_scale_inv`."""
    path = SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "moe_decode.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_requantize_fp4"
    )
    src = ast.unparse(fn)
    assert "cache_channel_scales_2d" in src
    assert "w13_weight_scale_inv" in src
    assert "w2_weight_scale_inv" in src


def test_nonep_fused_moe_gmm_widens_per_channel_fp4_only(monkeypatch):
    """`nonep_moe/fused_moe_gmm.py:fused_moe_func` widens per-channel single-block
    `float4_e2m1fn` weights (`w1_scale.shape[1] == 1, K >= 256, rhs_quant_dtype=None`)
    to `float8_e4m3fn`, while leaving block-16/block-128 W4A16/W4A8 FP4 untouched."""
    fake_jnp = _install_fake_jax(monkeypatch)
    nonep_pkg = "vllm_torchtpu.models.qwen4_exp.experimental.kernels.nonep_moe"
    fake_nonep = types.ModuleType(nonep_pkg)
    fake_nonep.__path__ = [
        str(SRC_ROOT / "models/qwen4_exp/experimental/kernels/nonep_moe")
    ]

    for rel_mod in (
        "vllm_torchtpu.kernels.experimental.moe_dense_expert",
        "vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce",
        "vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper",
        "vllm_torchtpu.kernels.sparse_core.support",
        "vllm_torchtpu.logger",
        f"{nonep_pkg}.gmm_v2",
        f"{nonep_pkg}.ragged_gather_reduce_v3",
        f"{nonep_pkg}.ragged_gather_v2",
    ):
        m = types.ModuleType(rel_mod)
        for attr in (
            "can_use_dense_expert",
            "dense_expert_moe",
            "ragged_gather_reduce",
            "ragged_gather_reduce_v2",
            "get_sparse_core_info",
            "LHS_QUANT_BLOCK",
            "calculate_tiling",
            "get_packing_factor",
            "gmm_mlp_v2",
            "gmm_v2",
            "pack_fp8_rows",
            "packed_gather_words",
            "token_block_alignment",
            "padded_gather_rows",
            "ragged_gather_v2",
        ):
            setattr(m, attr, lambda *a, **kw: None)
        m.init_logger = lambda _name: SimpleNamespace(info_once=lambda *a, **kw: None)
        m.get_packing_factor = lambda *a, **kw: 1
        monkeypatch.setitem(sys.modules, rel_mod, m)
    monkeypatch.setitem(sys.modules, nonep_pkg, fake_nonep)

    mod = _load_module_at(
        f"{nonep_pkg}.fused_moe_gmm",
        "models/qwen4_exp/experimental/kernels/nonep_moe/fused_moe_gmm.py",
    )
    captured = {}

    class _Out:
        def __getitem__(self, _idx):
            return "out"

    def _capture_moe_gmm(*args, **kwargs):
        captured["w1"] = args[1]
        captured["w2"] = args[4]
        return _Out()

    monkeypatch.setattr(mod, "can_use_dense_expert", lambda *a, **kw: False)
    monkeypatch.setattr(
        mod,
        "prepare_routed_gmm_inputs",
        lambda *a, **kw: (None, "gs", "ari", "twf", "vm", "tis"),
    )
    monkeypatch.setattr(mod, "moe_gmm", _capture_moe_gmm)

    def _arr(shape, dt):
        a = SimpleNamespace(shape=shape, ndim=len(shape), dtype=dt)
        a.astype = lambda new_dt: _arr(shape, new_dt)
        a.reshape = lambda *s: _arr(s, dt)
        return a

    x = _arr((16, 256), fake_jnp.bfloat16)
    tw = _arr((16, 2), fake_jnp.bfloat16)
    ti = _arr((16, 2), fake_jnp.int32)
    w1_pc = _arr((4, 256, 256), fake_jnp.float4_e2m1fn)
    w2_pc = _arr((4, 256, 256), fake_jnp.float4_e2m1fn)
    s1_pc = _arr((4, 1, 256), fake_jnp.float32)
    s2_pc = _arr((4, 1, 256), fake_jnp.float32)
    mod.fused_moe_func(
        x, w1_pc, w2_pc, s1_pc, s2_pc, None, None, tw, ti, topk=2, use_sparse_core=False
    )
    assert captured["w1"].dtype == fake_jnp.float8_e4m3fn
    assert captured["w2"].dtype == fake_jnp.float8_e4m3fn

    # Block-128 FP4 (`blocks = 2 > 1`) MUST stay `float4_e2m1fn`!
    s1_blk = _arr((4, 2, 1, 256), fake_jnp.float32)
    s2_blk = _arr((4, 2, 1, 256), fake_jnp.float32)
    mod.fused_moe_func(
        x,
        w1_pc,
        w2_pc,
        s1_blk,
        s2_blk,
        None,
        None,
        tw,
        ti,
        topk=2,
        use_sparse_core=False,
    )
    assert captured["w1"].dtype == fake_jnp.float4_e2m1fn
    assert captured["w2"].dtype == fake_jnp.float4_e2m1fn

    # 4D per-channel scale `(4, 1, 1, 256)` also widens cleanly to `float8_e4m3fn`:
    s1_4d = _arr((4, 1, 1, 256), fake_jnp.float32)
    s2_4d = _arr((4, 1, 1, 256), fake_jnp.float32)
    mod.fused_moe_func(
        x, w1_pc, w2_pc, s1_4d, s2_4d, None, None, tw, ti, topk=2, use_sparse_core=False
    )
    assert captured["w1"].dtype == fake_jnp.float8_e4m3fn
    assert captured["w2"].dtype == fake_jnp.float8_e4m3fn


# ---------------------------------------------------------------------------
# 5. Fix 3 & Audit #3: model.py:944 & cache.py:295 PP>1 stage-bounded iteration
# ---------------------------------------------------------------------------


def test_qwen4_exp_model_step_plan_layer_skips_pp_missing_layers():
    """Verify `self._step_plan_layer` assignment in `Qwen4ExpBackbone.__init__` iterates
    `self.stage` rather than all `self.layers`, so PP>1 stages with `PPMissingLayer`
    slots outside `self.stage` never raise `AttributeError`."""
    model_path = SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "model.py"
    tree = ast.parse(model_path.read_text(), filename=str(model_path))

    assign_node = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "_step_plan_layer"
        ):
            assign_node = node
            break
    assert assign_node is not None, "Could not find self._step_plan_layer assignment"

    expr_src = ast.unparse(assign_node.value)
    assert "self.stage" in expr_src, (
        f"_step_plan_layer must iterate self.stage for PP>1 safety; got: {expr_src}"
    )

    class _MissingLayer:
        """Simulates vLLM PPMissingLayer (intentionally has no `layer_type`)."""

    def _eval_step_plan(layers, stage):
        dummy_self = SimpleNamespace(layers=layers, stage=stage)
        env = {
            "self": dummy_self,
            "cast": lambda _tp, x: x,
            "Qwen4ExpDecoderLayer": object,
            "Sequence": object,
        }
        return eval(
            compile(ast.Expression(assign_node.value), "<step_plan>", "eval"), env
        )

    # PP=3, rank 1 owns layers [2, 3]; layers 0, 1, 4, 5 are PPMissingLayer.
    layers = [
        _MissingLayer(),
        _MissingLayer(),
        SimpleNamespace(layer_type="linear_attention", self_attn=SimpleNamespace()),
        SimpleNamespace(
            layer_type="full_attention",
            self_attn=SimpleNamespace(step_plan_enabled=True),
        ),
        _MissingLayer(),
        _MissingLayer(),
    ]
    assert _eval_step_plan(layers, range(2, 4)) == 3

    layers_disabled = [
        _MissingLayer(),
        _MissingLayer(),
        SimpleNamespace(layer_type="linear_attention", self_attn=SimpleNamespace()),
        SimpleNamespace(
            layer_type="full_attention",
            self_attn=SimpleNamespace(step_plan_enabled=False),
        ),
        _MissingLayer(),
        _MissingLayer(),
    ]
    assert _eval_step_plan(layers_disabled, range(2, 4)) is None


def test_qwen4_exp_cache_group_check_skips_pp_missing_layers():
    """Verify `cache.py:294-300` iterates `self.model.model.stage` when present
    (skipping `PPMissingLayer` on PP>1), while preserving backward compatibility
    with mocks that omit `.stage`."""
    cache_path = SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "cache.py"
    text = cache_path.read_text()
    tree = ast.parse(text, filename=str(cache_path))

    role_comp = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.SetComp) and "full_attention" in ast.unparse(n)
    )
    comp_src = ast.unparse(role_comp)
    assert "enumerate(self.model.model.layers)" not in comp_src
    assert "stage_indices" in comp_src
    assert (
        'getattr(self.model.model, "stage"' in text or "self.model.model.stage" in text
    )

    class _MissingLayer:
        pass

    layers = [
        _MissingLayer(),
        _MissingLayer(),
        SimpleNamespace(layer_type="linear_attention"),
        SimpleNamespace(layer_type="full_attention"),
        _MissingLayer(),
    ]
    model_backbone = SimpleNamespace(layers=layers, stage=range(2, 4))
    fake_self = SimpleNamespace(
        model=SimpleNamespace(model=model_backbone),
        group_ids={
            "model.layers.3.self_attn": 1,
            "model.layers.3.self_attn.compressed_k": 2,
        },
    )
    stage = getattr(fake_self.model.model, "stage", None)
    stage_indices = range(len(fake_self.model.model.layers)) if stage is None else stage
    for role in ("self_attn", "self_attn.compressed_k"):
        groups = eval(
            compile(ast.Expression(role_comp), "<cache_groups>", "eval"),
            {"self": fake_self, "role": role, "stage_indices": stage_indices},
        )
        assert len(groups) == 1

    # Mock without `.stage` still works cleanly (`test_cache.py` compatibility):
    legacy_self = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(layer_type="full_attention")])
        ),
        group_ids={"model.layers.0.self_attn": 7},
    )
    legacy_stage = getattr(legacy_self.model.model, "stage", None)
    legacy_indices = (
        range(len(legacy_self.model.model.layers))
        if legacy_stage is None
        else legacy_stage
    )
    legacy_groups = eval(
        compile(ast.Expression(role_comp), "<cache_groups_legacy>", "eval"),
        {"self": legacy_self, "role": "self_attn", "stage_indices": legacy_indices},
    )
    assert legacy_groups == {7}
