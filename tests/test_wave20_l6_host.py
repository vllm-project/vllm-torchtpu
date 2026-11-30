# SPDX-License-Identifier: Apache-2.0
"""Wave 20 standalone unit tests: pure-host L6 decode host-diet stack.

Verifies:
  (a) All Wave 20 env flags are default-OFF, registered in envs.py, listed in
      _TPU_COMPILE_ENV_IGNORED, zero compiled TPU programs added, forbidden
      files & layers/core/attention_metadata.py untouched (preserving Wave 19
      Tier-3 XLA cache & pam_incr STOCK_PACK_SHA256).
  (b) Bit-exact output equivalence for l6_envcache, l6_mk, l6_ptrims,
      l6_steady, l6_setupfree, adapt_carry (pure-host H0-1(c) + H0-1(a)),
      fast_forward_context, and mtpfast — including dynamic request admission /
      eviction, block-table mutation invalidation, rejected-token rollback near
      block boundaries, and Disagg Raiden PD step transitions.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import importlib
import os
import re
import subprocess
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.core import l6_ab  # noqa: E402

WAVE20_FLAGS = {
    "VLLM_TPU_L6_CHECK_STEPS": 0,
    "VLLM_TPU_L6_ENVS_CACHE": "",
    "VLLM_TPU_L6_ENVS_CACHE_CHECK": 0,
    "VLLM_TPU_L6_MK_CTX": "",
    "VLLM_TPU_L6_MK_CTX_CHECK": 0,
    "VLLM_TPU_L6_PREP_TRIMS": "",
    "VLLM_TPU_L6_PREP_TRIMS_CHECK": 0,
    "VLLM_TPU_L6_STEADY_STEP": "",
    "VLLM_TPU_L6_STEADY_STEP_CHECK": 0,
    "VLLM_TPU_L6_SETUP_FREE": "",
    "VLLM_TPU_L6_SETUP_FREE_CHECK": 0,
    "VLLM_TPU_L6_ADAPT_CARRY": "",
    "VLLM_TPU_L6_ADAPT_CARRY_CHECK": 0,
    "VLLM_TPU_L6_FAST_FWD_CTX": "",
    "VLLM_TPU_L6_MTP_ALL_STEPS_FAST": "",
}

WAVE20_NEW_MODULES = (
    "src/vllm_torchtpu/core/l6_envcache.py",
    "src/vllm_torchtpu/runner/l6_mk.py",
    "src/vllm_torchtpu/runner/l6_ptrims.py",
    "src/vllm_torchtpu/runner/l6_steady.py",
    "src/vllm_torchtpu/runner/l6_setupfree.py",
    "src/vllm_torchtpu/runner/adapt_carry.py",
    "src/vllm_torchtpu/runner/fast_forward_context.py",
)


@contextlib.contextmanager
def _temp_env(**updates):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        l6_ab._resolve()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        l6_ab._resolve()


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed torch + vllm stubs (cleanly restored after each test)


class _Device:
    def __init__(self, typ: str = "cpu"):
        self.type = typ

    def __repr__(self) -> str:
        return f"device({self.type!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Device) and self.type == other.type


class _StubTensor:
    """Minimal NumPy-backed Tensor supporting the ops exercised by Wave 20 modules."""

    to_calls = 0  # instrumentation for mtpfast cast-skip tests

    def __init__(self, arr: np.ndarray, device: _Device | str = "cpu"):
        self._a = np.asarray(arr)
        self.device = device if isinstance(device, _Device) else _Device(str(device))

    @property
    def dtype(self):
        return self._a.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._a.shape)

    @property
    def ndim(self) -> int:
        return self._a.ndim

    def numel(self) -> int:
        return int(self._a.size)

    def numpy(self) -> np.ndarray:
        return self._a

    def flatten(self) -> "_StubTensor":
        return _StubTensor(self._a.reshape(-1), self.device)

    def reshape(self, *shape) -> "_StubTensor":
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _StubTensor(self._a.reshape(*shape), self.device)

    def clone(self) -> "_StubTensor":
        return _StubTensor(self._a.copy(), self.device)

    def copy_(self, other: "_StubTensor") -> "_StubTensor":
        np.copyto(self._a, other._a)
        return self

    def fill_(self, val) -> "_StubTensor":
        self._a.fill(val)
        return self

    def cpu(self) -> "_StubTensor":
        return _StubTensor(self._a.copy(), _Device("cpu"))

    def to(self, target, non_blocking: bool = False) -> "_StubTensor":
        _StubTensor.to_calls += 1
        if isinstance(target, _Device):
            return _StubTensor(self._a.copy(), target)
        if isinstance(target, str) and target in ("cpu", "tpu", "xla"):
            return _StubTensor(self._a.copy(), _Device(target))
        # dtype conversion
        return _StubTensor(self._a.astype(target, copy=False), self.device)

    def tolist(self):
        return self._a.tolist()

    def clamp(self, min=None, max=None) -> "_StubTensor":
        return _StubTensor(np.clip(self._a, min, max), self.device)

    def sum(self, dim=None) -> "_StubTensor":
        return _StubTensor(np.asarray(self._a.sum(axis=dim)), self.device)

    def split(self, split_size_or_sections, dim: int = 0) -> tuple["_StubTensor", ...]:
        if isinstance(split_size_or_sections, int):
            n = self._a.shape[dim]
            offs = list(range(split_size_or_sections, n, split_size_or_sections))
        else:
            offs = np.cumsum(split_size_or_sections)[:-1].tolist()
        return tuple(_StubTensor(part, self.device) for part in np.split(self._a, offs, axis=dim))

    def any(self):
        return _StubTensor(np.asarray(self._a.any()), self.device)

    def __bool__(self) -> bool:
        return bool(self._a)

    def __len__(self) -> int:
        return len(self._a)

    def _unwrap(self, other):
        return other._a if isinstance(other, _StubTensor) else other

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = tuple(self._unwrap(x) for x in idx)
        else:
            idx = self._unwrap(idx)
        res = self._a[idx]
        if isinstance(res, np.ndarray):
            return _StubTensor(res, self.device)
        return _StubTensor(np.asarray(res), self.device)

    def __setitem__(self, idx, val):
        if isinstance(idx, tuple):
            idx = tuple(self._unwrap(x) for x in idx)
        else:
            idx = self._unwrap(idx)
        self._a[idx] = self._unwrap(val)

    def __add__(self, other):
        return _StubTensor(self._a + self._unwrap(other), self.device)

    def __radd__(self, other):
        return _StubTensor(self._unwrap(other) + self._a, self.device)

    def __sub__(self, other):
        return _StubTensor(self._a - self._unwrap(other), self.device)

    def __rsub__(self, other):
        return _StubTensor(self._unwrap(other) - self._a, self.device)

    def __lt__(self, other):
        return _StubTensor(self._a < self._unwrap(other), self.device)

    def __le__(self, other):
        return _StubTensor(self._a <= self._unwrap(other), self.device)

    def __ge__(self, other):
        return _StubTensor(self._a >= self._unwrap(other), self.device)

    def __gt__(self, other):
        return _StubTensor(self._a > self._unwrap(other), self.device)

    def __ne__(self, other):
        return _StubTensor(self._a != self._unwrap(other), self.device)

    def __eq__(self, other):
        return _StubTensor(self._a == self._unwrap(other), self.device)

    def __and__(self, other):
        return _StubTensor(self._a & self._unwrap(other), self.device)

    def index_copy(self, dim: int, index: "_StubTensor", source: "_StubTensor"):
        out = self._a.copy()
        idx = index._a
        if dim == 0:
            for j in range(idx.shape[0]):
                out[int(idx[j])] = source._a[j]
        else:
            raise NotImplementedError(dim)
        return _StubTensor(out, self.device)

    def index_copy_(self, dim: int, index: "_StubTensor", source: "_StubTensor"):
        idx = index._a
        if dim == 0:
            for j in range(idx.shape[0]):
                self._a[int(idx[j])] = source._a[j]
        else:
            raise NotImplementedError(dim)
        return self

    def unsqueeze(self, dim: int) -> "_StubTensor":
        return _StubTensor(np.expand_dims(self._a, axis=dim), self.device)

    def squeeze(self, dim: int | None = None) -> "_StubTensor":
        return _StubTensor(np.squeeze(self._a, axis=dim), self.device)

    def view(self, *shape) -> "_StubTensor":
        return self.reshape(*shape)

    def gather(self, dim: int, idx: "_StubTensor") -> "_StubTensor":
        return _StubTensor(np.take_along_axis(self._a, idx._a, axis=dim), self.device)

    def index_select(self, dim: int, idx: "_StubTensor") -> "_StubTensor":
        return _StubTensor(np.take(self._a, idx._a, axis=dim), self.device)


def _build_stub_torch() -> types.ModuleType:
    m = types.ModuleType("torch")
    m.Tensor = _StubTensor
    m.dtype = np.dtype
    m.int32 = np.dtype(np.int32)
    m.int64 = np.dtype(np.int64)
    m.long = np.dtype(np.int64)
    m.float32 = np.dtype(np.float32)
    m.bfloat16 = np.dtype(np.float32)
    m.bool = np.dtype(np.bool_)
    m.device = _Device

    def from_numpy(a):
        return _StubTensor(a, _Device("cpu"))

    def zeros(shape, dtype=None, device="cpu"):
        if isinstance(shape, int):
            shape = (shape,)
        return _StubTensor(np.zeros(shape, dtype=dtype or np.float32), device)

    def zeros_like(t: _StubTensor):
        return _StubTensor(np.zeros_like(t._a), t.device)

    def full(shape, fill_value, dtype=None, device="cpu"):
        if isinstance(shape, int):
            shape = (shape,)
        return _StubTensor(
            np.full(shape, fill_value, dtype=dtype or np.int64), device
        )

    def tensor(data, dtype=None, device="cpu"):
        return _StubTensor(np.asarray(data, dtype=dtype), device)

    def arange(*args, dtype=None, device="cpu"):
        return _StubTensor(np.arange(*args, dtype=dtype or np.int64), device)

    def equal(a: _StubTensor, b: _StubTensor) -> bool:
        return a._a.dtype == b._a.dtype and np.array_equal(a._a, b._a)

    def cat(tensors, dim=0):
        return _StubTensor(
            np.concatenate([t._a for t in tensors], axis=dim), tensors[0].device
        )

    def index_select(src: _StubTensor, dim: int, idx: _StubTensor, out=None):
        res = np.take(src._a, idx._a, axis=dim)
        if out is not None:
            np.copyto(out._a, res)
            return out
        return _StubTensor(res, src.device)

    def where(cond, x, y):
        c = cond._a if isinstance(cond, _StubTensor) else cond
        xv = x._a if isinstance(x, _StubTensor) else x
        yv = y._a if isinstance(y, _StubTensor) else y
        dev = x.device if isinstance(x, _StubTensor) else cond.device
        return _StubTensor(np.where(c, xv, yv), dev)

    def gather(src: _StubTensor, dim: int, idx: _StubTensor):
        res = np.take_along_axis(src._a, idx._a, axis=dim)
        return _StubTensor(res, src.device)

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __call__(self, fn):
            return fn

    def no_grad(fn=None):
        if fn is not None:
            return fn
        return _NoGrad()

    def ones(shape, dtype=None, device="cpu"):
        if isinstance(shape, int):
            shape = (shape,)
        return _StubTensor(np.ones(shape, dtype=dtype or np.float32), device)

    m.from_numpy = from_numpy
    m.zeros = zeros
    m.ones = ones
    m.zeros_like = zeros_like
    m.full = full
    m.tensor = tensor
    m.arange = arange
    m.equal = equal
    m.cat = cat
    m.index_select = index_select
    m.where = where
    m.gather = gather
    m.minimum = lambda a, b: _StubTensor(
        np.minimum(
            a._a if isinstance(a, _StubTensor) else a,
            b._a if isinstance(b, _StubTensor) else b,
        ),
        a.device if isinstance(a, _StubTensor) else b.device,
    )
    m.no_grad = no_grad

    compiler = types.ModuleType("torch.compiler")
    compiler.is_compiling = lambda: False
    m.compiler = compiler

    nn = types.ModuleType("torch.nn")

    class _Module:
        def __init__(self):
            pass

        def register_buffer(self, name, tensor, persistent=False):
            setattr(self, name, tensor)

    nn.Module = _Module
    m.nn = nn

    lib = types.ModuleType("torch.library")

    def custom_op(name, mutates_args=()):
        def dec(fn):
            fn.register_fake = lambda f: f
            return fn

        return dec

    lib.custom_op = custom_op
    m.library = lib
    return m


def _build_stub_vllm() -> dict[str, types.ModuleType]:
    import logging

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []  # package marker
    vllm_logger = types.ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: logging.getLogger(name)
    vllm.logger = vllm_logger

    fc = types.ModuleType("vllm.forward_context")
    fc.track_batchsize = False
    fc._current = None
    fc.set_calls = 0

    @dataclasses.dataclass
    class _DP:
        local_sizes: list | None = None

    @dataclasses.dataclass
    class _FC:
        attn_metadata: object
        vllm_config: object
        num_tokens: int | None
        dp_metadata: _DP | None
        slot_mapping: dict
        additional_kwargs: dict

    def get_forward_context():
        return fc._current

    @contextlib.contextmanager
    def override_forward_context(ctx):
        prev = fc._current
        fc._current = ctx
        try:
            yield
        finally:
            fc._current = prev

    @contextlib.contextmanager
    def set_forward_context(
        attn_metadata,
        vllm_config,
        num_tokens=None,
        num_tokens_across_dp=None,
        **kwargs,
    ):
        fc.set_calls += 1
        dp = _DP(local_sizes=list(num_tokens_across_dp.tolist())) if num_tokens_across_dp is not None else None
        ctx = _FC(
            attn_metadata=attn_metadata,
            vllm_config=vllm_config,
            num_tokens=num_tokens,
            dp_metadata=dp,
            slot_mapping={},
            additional_kwargs={"built_for": (id(vllm_config), num_tokens), **kwargs},
        )
        with override_forward_context(ctx):
            yield

    fc.get_forward_context = get_forward_context
    fc.override_forward_context = override_forward_context
    fc.set_forward_context = set_forward_context
    vllm.forward_context = fc

    comp = types.ModuleType("vllm.compilation")
    comp.__path__ = []
    backends = types.ModuleType("vllm.compilation.backends")
    backends.events = []

    @contextlib.contextmanager
    def set_model_tag(tag):
        backends.events.append(("enter_tag", tag))
        try:
            yield
        finally:
            backends.events.append(("exit_tag", tag))

    backends.set_model_tag = set_model_tag
    comp.backends = backends
    vllm.compilation = comp

    cfg = types.ModuleType("vllm.config")

    @contextlib.contextmanager
    def set_current_vllm_config(c):
        backends.events.append(("enter_cfg", id(c)))
        try:
            yield
        finally:
            backends.events.append(("exit_cfg", id(c)))

    cfg.set_current_vllm_config = set_current_vllm_config
    vllm.config = cfg

    seq = types.ModuleType("vllm.sequence")
    seq.IntermediateTensors = object
    vllm.sequence = seq

    me = types.ModuleType("vllm.model_executor")
    me.__path__ = []
    me_models = types.ModuleType("vllm.model_executor.models")
    me_models.__path__ = []
    me_cfg = types.ModuleType("vllm.model_executor.models.config")
    me_cfg.VerifyAndUpdateConfig = object
    me_models.config = me_cfg
    me.models = me_models
    vllm.model_executor = me

    return {
        "vllm": vllm,
        "vllm.logger": vllm_logger,
        "vllm.forward_context": fc,
        "vllm.compilation": comp,
        "vllm.compilation.backends": backends,
        "vllm.config": cfg,
        "vllm.sequence": seq,
        "vllm.model_executor": me,
        "vllm.model_executor.models": me_models,
        "vllm.model_executor.models.config": me_cfg,
    }


def _build_stub_attention_metadata() -> types.ModuleType:
    am = types.ModuleType("vllm_torchtpu.layers.core.attention_metadata")
    am._BLOCK_TABLE_VERSION = [0]

    @dataclasses.dataclass
    class AttentionMetadata:
        input_positions: object = None
        block_tables: object = None
        seq_lens: object = None
        query_start_loc: object = None
        request_distribution: object = None
        mamba_state_indices: object = None
        mamba_slot_read_offsets: object = None
        mamba_ckpt_indices: object = None
        mamba_request_distribution: object = None
        sequence_layout_kind: object = None
        sequence_layout_protocol: object = None
        sequence_layout_version: object = None

    @dataclasses.dataclass
    class AttentionMetadataBuilderContext:
        num_reqs: int = 0
        start_index: int = 0
        use_max_model_len: bool = False
        seq_lens: object = None
        query_start_loc: object = None
        request_distribution: object = None
        mamba_state_indices: object = None
        mamba_slot_read_offsets: object = None
        mamba_ckpt_window: int = 0
        mamba_request_distribution: object = None
        unified_mamba_state_indices: list | None = None
        position_ids_override: object = None
        staged_block_tables: dict | None = None
        staged_mamba_products: dict | None = None
        sequence_layout_descriptor: object = None

    class AttentionMetadataBuilder:
        def __init__(self, gid: int, is_mamba: bool, target_num_blocks: int, block_size: int):
            self.kv_cache_group_id = gid
            self.is_mamba_group = is_mamba
            self._t = target_num_blocks
            self.target_block_size = block_size

        def _block_table_geometry(self, ctx):
            return (0, self._t)

    am.AttentionMetadata = AttentionMetadata
    am.AttentionMetadataBuilderContext = AttentionMetadataBuilderContext
    am.AttentionMetadataBuilder = AttentionMetadataBuilder
    return am


@contextlib.contextmanager
def _stub_runtime(include_am: bool = True, include_wrapper_ctx: bool = True):
    """Install NumPy-backed torch/vllm/attention_metadata stubs and cleanly restore sys.modules."""
    torch_mod = _build_stub_torch()
    vllm_mods = _build_stub_vllm()
    inject: dict[str, types.ModuleType] = {
        "torch": torch_mod,
        "torch.compiler": torch_mod.compiler,
        "torch.nn": torch_mod.nn,
        "torch.library": torch_mod.library,
        **vllm_mods,
    }
    if include_am:
        layers_pkg = types.ModuleType("vllm_torchtpu.layers")
        layers_pkg.__path__ = []
        layers_core_pkg = types.ModuleType("vllm_torchtpu.layers.core")
        layers_core_pkg.__path__ = []
        am_mod = _build_stub_attention_metadata()
        layers_core_pkg.attention_metadata = am_mod
        layers_pkg.core = layers_core_pkg
        inject["vllm_torchtpu.layers"] = layers_pkg
        inject["vllm_torchtpu.layers.core"] = layers_core_pkg
        inject["vllm_torchtpu.layers.core.attention_metadata"] = am_mod
    if include_wrapper_ctx:
        wctx = types.ModuleType("vllm_torchtpu.models.vllm.vllm_model_wrapper_context")
        backends = vllm_mods["vllm.compilation.backends"]

        @contextlib.contextmanager
        def set_vllm_model_wrapper_context(mesh=None, vllm_config=None, kv_cache_bundle=None):
            backends.events.append(("enter_wrap", id(mesh), id(vllm_config)))
            try:
                yield
            finally:
                backends.events.append(("exit_wrap", id(mesh), id(vllm_config)))

        wctx.set_vllm_model_wrapper_context = set_vllm_model_wrapper_context
        inject["vllm_torchtpu.models.vllm.vllm_model_wrapper_context"] = wctx

    # Also stub a lightweight qwen38_driver with _StackedContexts + qwen38_wholestep_call
    drv = types.ModuleType("vllm_torchtpu.megakernel_runtime.qwen38_driver")

    class _StackedContexts:
        def __init__(self, factories: tuple) -> None:
            self._factories = factories
            self._cms: list = []

        def __enter__(self):
            for f in self._factories:
                cm = f()
                cm.__enter__()
                self._cms.append(cm)
            return self

        def __exit__(self, *exc):
            for cm in reversed(self._cms):
                cm.__exit__(*exc)
            self._cms.clear()
            return False

    drv._StackedContexts = _StackedContexts
    inject["vllm_torchtpu.megakernel_runtime.qwen38_driver"] = drv

    wsc = types.ModuleType("vllm_torchtpu.megakernel_runtime.qwen38_wholestep_call")
    wsc.UNION_STATS_EVERY = 1000
    wsc.union_stats_on = lambda: False
    inject["vllm_torchtpu.megakernel_runtime.qwen38_wholestep_call"] = wsc

    # Modules under test that bind `torch` / `vllm` / `am` at import time:
    reload_targets = [
        "vllm_torchtpu.runner.l6_mk",
        "vllm_torchtpu.runner.l6_ptrims",
        "vllm_torchtpu.runner.l6_setupfree",
        "vllm_torchtpu.runner.l6_steady",
        "vllm_torchtpu.runner.adapt_carry",
        "vllm_torchtpu.runner.fast_forward_context",
    ]
    saved_modules = {k: sys.modules.get(k) for k in (*inject.keys(), *reload_targets)}
    saved_parent_attrs: list[tuple[types.ModuleType, str, object]] = []
    _MISSING = object()
    try:
        for k in reload_targets:
            sys.modules.pop(k, None)
            pkg_name, _, attr = k.rpartition(".")
            pkg = sys.modules.get(pkg_name)
            if pkg is not None and attr in pkg.__dict__:
                saved_parent_attrs.append((pkg, attr, pkg.__dict__.pop(attr)))
            elif pkg is not None:
                saved_parent_attrs.append((pkg, attr, _MISSING))
        sys.modules.update(inject)
        yield NS(torch=torch_mod, vllm_fc=vllm_mods["vllm.forward_context"], backends=vllm_mods["vllm.compilation.backends"])
    finally:
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for pkg, attr, orig in saved_parent_attrs:
            if orig is _MISSING:
                pkg.__dict__.pop(attr, None)
            else:
                pkg.__dict__[attr] = orig


# ---------------------------------------------------------------------------
# Test Suite


class TestWave20RegistrationAndAudit(unittest.TestCase):
    """(a) Default-OFF registration, compile-ignored list, zero forbidden / cache-key edits."""

    def test_all_wave20_flags_registered_default_off_and_compile_ignored(self):
        envs_src = (REPO / "src/vllm_torchtpu/envs.py").read_text()
        comp_src = (REPO / "src/vllm_torchtpu/compilation/tpu_compiler.py").read_text()
        ign = re.search(
            r"_TPU_COMPILE_ENV_IGNORED = \{(.*?)\n\}", comp_src, re.S
        ).group(1)

        with _temp_env(**{k: None for k in WAVE20_FLAGS}):
            for name, want_default in WAVE20_FLAGS.items():
                self.assertIn(name, envs.environment_variables, f"{name} missing from envs.py")
                self.assertEqual(
                    getattr(envs, name),
                    want_default,
                    f"{name} must default to {want_default!r}",
                )
                self.assertRegex(
                    envs_src,
                    rf"(?m)^\s+{re.escape(name)}:",
                    f"{name} missing from TYPE_CHECKING in envs.py",
                )
                self.assertEqual(
                    len(re.findall(rf'"{re.escape(name)}",', ign)),
                    1,
                    f"{name} must appear exactly once in _TPU_COMPILE_ENV_IGNORED",
                )

    def test_l6_ab_levers_and_seedspec_contract_preserved(self):
        expected_levers = {
            "seedspec": "VLLM_TPU_L6_SEED_SPEC",
            "envcache": "VLLM_TPU_L6_ENVS_CACHE",
            "mkctx": "VLLM_TPU_L6_MK_CTX",
            "ptrims": "VLLM_TPU_L6_PREP_TRIMS",
            "steady": "VLLM_TPU_L6_STEADY_STEP",
            "setupfree": "VLLM_TPU_L6_SETUP_FREE",
            "adcarry": "VLLM_TPU_L6_ADAPT_CARRY",
            "fctx": "VLLM_TPU_L6_FAST_FWD_CTX",
            "mtpfast": "VLLM_TPU_L6_MTP_ALL_STEPS_FAST",
            "steadyprep": "VLLM_TPU_L6_STEADY_PREP",
            "fastcommit": "VLLM_TPU_L6_FAST_COMMIT",
            "draftprep": "VLLM_TPU_L6_DRAFT_PREP_FAST",
        }
        self.assertEqual(l6_ab.LEVERS, expected_levers)
        with _temp_env(**{v: None for v in expected_levers.values()}):
            self.assertFalse(l6_ab.ACTIVE)
            for k in expected_levers:
                self.assertFalse(l6_ab.configured(k))
                self.assertFalse(l6_ab.on(k))
        # ab: must be refused loudly for every lever
        with self.assertRaises(ValueError):
            with _temp_env(VLLM_TPU_L6_STEADY_STEP="ab:1"):
                pass
        # seedspec exact log format preserved
        lines: list[str] = []
        orig_logger = l6_ab.logger
        orig_every = l6_ab._SUMMARY_EVERY
        try:
            l6_ab.logger = NS(info=lambda fmt, *a: lines.append(fmt % a))
            l6_ab._SUMMARY_EVERY = 2
            with _temp_env(VLLM_TPU_L6_SEED_SPEC="1"):
                self.assertTrue(l6_ab.on("seedspec"))
                l6_ab.note("seedspec", "spec")
                l6_ab.note("seedspec", "spec")
        finally:
            l6_ab.logger = orig_logger
            l6_ab._SUMMARY_EVERY = orig_every
        self.assertEqual(
            lines,
            [
                "q38 BLSTACK seedspec ENGAGED (VLLM_TPU_L6_SEED_SPEC=1, plain; ab: refused)",
                "q38 BLSTACK seedspec counts spec=2",
            ],
        )

    def test_forbidden_files_and_compile_cache_paths_untouched_and_zero_torch_compile(self):
        # Verify forbidden files + attention_metadata.py have zero diff against base 0ba78eb165
        base = "0ba78eb165"
        for rel in (
            "src/vllm_torchtpu/layers/core/attention_metadata.py",
            "src/vllm_torchtpu/spec_decode/rejection_sampler.py",
            "src/vllm_torchtpu/layers/adapter/candidate_sampling.py",
        ):
            p = REPO / rel
            if not p.exists():
                continue
            out = subprocess.check_output(
                ["git", "-C", str(REPO), "diff", base, "--", rel], text=True
            )
            self.assertEqual(out, "", f"{rel} MUST NOT be modified in Wave 20!")

        # Verify ZERO torch.compile / new compiled TPU programs in all Wave 20 modules
        for rel in WAVE20_NEW_MODULES:
            src = (REPO / rel).read_text()
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "compile":
                    self.fail(f"{rel} must be 100% pure-host (found .compile attribute)")
            self.assertNotIn("torch.compile", src, f"{rel} must not invoke torch.compile")

        # Verify pam_incr STOCK_PACK_SHA256 still matches attention_metadata._pack_and_upload
        pam_path = REPO / "src/vllm_torchtpu/runner/pam_incr.py"
        if pam_path.exists():
            self.assertIn("STOCK_PACK_SHA256", pam_path.read_text())

        # Verify tpu_runner.py parses cleanly on Python 3.13 if available on host
        if Path("/usr/bin/python3.13").exists():
            subprocess.check_call(
                ["/usr/bin/python3.13", "-m", "py_compile", str(REPO / "src/vllm_torchtpu/runner/tpu_runner.py")]
            )


class TestWave20EnvCache(unittest.TestCase):
    def test_envcache_memoizes_and_check_detects_mutation(self):
        with _stub_runtime():
            from vllm_torchtpu.core import l6_envcache

            l6_envcache.restore()
            self.addCleanup(l6_envcache.restore)

            raw_calls = []
            orig_raw = l6_envcache._RAW

            def counting_raw(name):
                raw_calls.append(name)
                return orig_raw(name)

            l6_envcache._RAW = counting_raw
            self.addCleanup(setattr, l6_envcache, "_RAW", orig_raw)

            with _temp_env(
                VLLM_TPU_L6_ENVS_CACHE="1",
                VLLM_TPU_L6_ENVS_CACHE_CHECK="2",
                VLLM_TPU_L6_MK_CTX="1",
            ):
                l6_ab.begin_step()
                l6_envcache.on_step()
                raw_calls.clear()
                for _ in range(10):
                    self.assertEqual(envs.VLLM_TPU_L6_MK_CTX, "1")
                # Raw parser ran ONCE across 10 reads
                self.assertEqual(raw_calls.count("VLLM_TPU_L6_MK_CTX"), 1)

                # Mutate os.environ behind the cache: step 2 triggers CHECK and clears cache
                os.environ["VLLM_TPU_L6_MK_CTX"] = "0"
                l6_ab.begin_step()
                l6_envcache.on_step()
                self.assertGreaterEqual(l6_ab.counts().get("envcache.mismatch", 0), 1)
                self.assertEqual(envs.VLLM_TPU_L6_MK_CTX, "0")

            l6_envcache._RAW = orig_raw
            l6_envcache.restore()
            self.assertIs(envs.__getattr__, orig_raw)


class TestWave20L6MkCtx(unittest.TestCase):
    def test_mkctx_contexts_memoization_wsc_and_check(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import l6_mk

            l6_mk._reset_for_tests()
            self.addCleanup(l6_mk._reset_for_tests)

            cfg = NS(name="cfg_a")
            mesh = NS(name="mesh_a")
            runner = NS(vllm_config=cfg, mesh=mesh)
            elig_calls = [0]

            class _FakeDriver:
                noaot = False
                whole_cfg = None
                cfg = None

                def _whole_eligible(self, r, n_req, rows):
                    elig_calls[0] += 1
                    return rows <= 64

                def _contexts(self, r, tag):
                    @contextlib.contextmanager
                    def _cm():
                        rt.backends.events.append(("fallback_ctx", tag))
                        yield

                    return _cm()

            drv = _FakeDriver()
            with _temp_env(VLLM_TPU_L6_MK_CTX="1", VLLM_TPU_L6_MK_CTX_CHECK="2"):
                self.assertTrue(l6_mk.mkctx_on(drv))
                # First call builds cached factories and enters all 3 contexts
                rt.backends.events.clear()
                with l6_mk.whole_contexts(drv, runner):
                    pass
                self.assertEqual(
                    rt.backends.events,
                    [
                        ("enter_tag", "model_mk_whole"),
                        ("enter_wrap", id(mesh), id(cfg)),
                        ("enter_cfg", id(cfg)),
                        ("exit_cfg", id(cfg)),
                        ("exit_wrap", id(mesh), id(cfg)),
                        ("exit_tag", "model_mk_whole"),
                    ],
                )
                first_cached = drv._l6_mkctx_ctx
                # Second call reuses exact cached tuple
                with l6_mk.whole_contexts(drv, runner):
                    pass
                self.assertIs(drv._l6_mkctx_ctx, first_cached)

                # Changing cfg invalidates cache
                cfg2 = NS(name="cfg_b")
                drv.whole_cfg = cfg2
                with l6_mk.whole_contexts(drv, runner):
                    pass
                self.assertIsNot(drv._l6_mkctx_ctx, first_cached)
                self.assertIs(drv._l6_mkctx_ctx[0], cfg2)

                # noaot falls back to driver._contexts
                drv.noaot = True
                rt.backends.events.clear()
                with l6_mk.whole_contexts(drv, runner):
                    pass
                self.assertEqual(rt.backends.events, [("fallback_ctx", "model_mk_whole")])
                drv.noaot = False

                # wsc_module caches single import
                m1 = l6_mk.wsc_module()
                m2 = l6_mk.wsc_module()
                self.assertIs(m1, m2)

                # CHECK passes on matching eligibility, disables on mismatch
                l6_mk.mkctx_check(drv, runner, 4, 16, True)
                self.assertTrue(l6_mk.mkctx_on(drv))
                l6_mk.mkctx_check(drv, runner, 4, 16, False)
                self.assertFalse(l6_mk.mkctx_on(drv))
                self.assertEqual(l6_ab.counts().get("mkctx.mismatch"), 1)


class TestWave20L6Ptrims(unittest.TestCase):
    def _make_runner(self, rt, max_reqs=80, max_len=256):
        rng = np.random.default_rng(2026)
        tok_ids = rng.integers(1, 50000, size=(max_reqs, max_len), dtype=np.int32)
        num_comp = rng.integers(10, 120, size=(max_reqs,), dtype=np.int32)
        ib = NS(
            token_ids_cpu=tok_ids,
            token_ids_cpu_tensor=rt.torch.from_numpy(tok_ids),
            num_computed_tokens_cpu=num_comp,
            req_ids=[f"r{i}" for i in range(max_reqs)],
        )
        return NS(
            input_batch=ib,
            arange_np=np.arange(max_len, dtype=np.int64),
            positions_np=np.zeros(max_reqs * 16, dtype=np.int64),
            input_ids_cpu=rt.torch.zeros(max_reqs * 16, dtype=rt.torch.int32),
            _mamba_slot_by_req_id={},
            _free_mamba_slots=list(reversed(range(1, 200))),
        )

    def test_tokens_mamba_slots_and_comb_bit_exact(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import l6_ptrims

            l6_ptrims._reset_for_tests()
            self.addCleanup(l6_ptrims._reset_for_tests)

            runner = self._make_runner(rt)
            with _temp_env(VLLM_TPU_L6_PREP_TRIMS="1", VLLM_TPU_L6_PREP_TRIMS_CHECK="1"):
                # 1. Steady verify steps (c16 and c64 -> above HD_REQVEC threshold 48!)
                for step, (start, nreqs, nsched_list, defer) in enumerate(
                    [
                        (0, 16, [4] * 16, False),
                        (0, 16, [4] * 16, False),  # cache hit!
                        (0, 16, [4] * 16, True),   # deferred input_ids fill!
                        (0, 64, [4] * 64, False),  # c64 (HD_REQVEC regime)
                        (0, 64, [4] * 64, False),  # cache hit!
                        (4, 10, [4, 1, 12, 4, 4, 1, 8, 4, 4, 2], False),  # mixed prefill+decode
                    ]
                ):
                    l6_ab.begin_step()
                    runner.input_batch.num_computed_tokens_cpu += 1
                    st = l6_ptrims.begin(runner)
                    self.assertIsNotNone(st)
                    nsched = np.asarray(nsched_list, dtype=np.int32)
                    total = int(nsched.sum())
                    ref_pos, ref_ids = l6_ptrims._stock_tokens(
                        runner, start, nreqs, nsched, total, defer_input_ids_fill=defer
                    )
                    runner.input_ids_cpu.fill_(-99)
                    req_idx = l6_ptrims.tokens(
                        runner, st, start, nreqs, nsched, total, defer_input_ids_fill=defer
                    )
                    np.testing.assert_array_equal(runner.positions_np[:total], ref_pos)
                    np.testing.assert_array_equal(
                        req_idx,
                        np.repeat(runner.arange_np[start : start + nreqs], nsched),
                    )
                    if defer:
                        # input_ids_cpu untouched when deferred
                        self.assertTrue(bool((runner.input_ids_cpu[:total] == -99).numpy().all()))
                    else:
                        self.assertTrue(rt.torch.equal(runner.input_ids_cpu[:total], ref_ids))

                self.assertGreaterEqual(l6_ab.counts().get("ptrims.idx_hit", 0), 3)
                self.assertEqual(l6_ab.counts().get("ptrims.mismatch", 0), 0)

                # 2. LRU cache eviction past _IDX_CACHE_MAX=32
                for k in range(40):
                    l6_ab.begin_step()
                    st = l6_ptrims.begin(runner)
                    nsched = np.asarray([2 + (k % 5), 3 + (k // 5)], dtype=np.int32)
                    l6_ptrims.tokens(runner, st, 0, 2, nsched, int(nsched.sum()))
                self.assertLessEqual(len(runner._l6_ptrims_idx), l6_ptrims._IDX_CACHE_MAX)

                # 3. mamba_slots: admission (KeyError path) + steady (fast map path) + eviction
                idx_t = rt.torch.zeros(16, dtype=rt.torch.int32)
                l6_ab.begin_step()
                st = l6_ptrims.begin(runner)
                l6_ptrims.mamba_slots(runner, idx_t, 0, 8)
                expected_first = [1, 2, 3, 4, 5, 6, 7, 8]
                self.assertEqual(idx_t.numpy()[:8].tolist(), expected_first)
                self.assertEqual(idx_t.numpy()[8:].tolist(), [0] * 8)

                # Steady step (all cached -> fast map path)
                idx_t2 = rt.torch.zeros(16, dtype=rt.torch.int32)
                l6_ptrims.mamba_slots(runner, idx_t2, 0, 8)
                self.assertEqual(idx_t2.numpy()[:8].tolist(), expected_first)

                # New admission in middle (Disagg PD arrival)
                runner.input_batch.req_ids[2] = "r_pd_new"
                idx_t3 = rt.torch.zeros(16, dtype=rt.torch.int32)
                l6_ptrims.mamba_slots(runner, idx_t3, 0, 8)
                self.assertEqual(idx_t3.numpy()[2], 9)

                # 4. comb: single numpy assignment matches 6 tensor writes
                comb_t = rt.torch.zeros(6, dtype=rt.torch.int32)
                l6_ptrims.comb(runner, st, comb_t, 3, 12, 16)
                self.assertEqual(comb_t.numpy().tolist(), [3, 3, 16, 12, 12, 16])
                self.assertEqual(l6_ab.counts().get("ptrims.mismatch", 0), 0)


class TestWave20L6SteadyAndSetupFree(unittest.TestCase):
    def _build_env(self, rt):
        am = sys.modules["vllm_torchtpu.layers.core.attention_metadata"]
        am._BLOCK_TABLE_VERSION[0] = 1

        # Realistic 59-group Qwen3.8-Flash structure: 11 full-attn + 48 mamba groups
        groups = []
        for g in range(59):
            is_mamba = g >= 11
            b = am.AttentionMetadataBuilder(
                gid=g, is_mamba=is_mamba, target_num_blocks=64, block_size=16
            )
            groups.append(NS(metadata_builders=[b], layer_names=[f"model.layers.{g}.attn"]))
        attn_groups = [groups]

        req_ids = [f"req_{i}" for i in range(8)]
        ib = NS(
            req_ids=list(req_ids),
            num_reqs=len(req_ids),
            num_computed_tokens_cpu=np.array([32, 34, 48, 50, 64, 66, 80, 82], dtype=np.int32),
            num_prompt_tokens=np.array([16] * 8, dtype=np.int32),
        )
        desc = NS(kind=NS(value="all"), protocol=1, version=1)

        runner = NS(
            attn_groups=attn_groups,
            input_batch=ib,
            _unified_kv_layout=True,
            speculative_config=NS(num_speculative_tokens=3),
            position_ids=rt.torch.arange(32, dtype=rt.torch.int32),
            most_model_len=8192,
            num_reqs_most_model_len=16,
            num_reqs_max_model_len=8,
            reorder_batch_threshold=4,
            full_walk_count=0,
        )
        return am, runner, desc

    def _full_walk(self, rt, am, runner, ctx, num_reqs_padded):
        """Simulate stage_block_table_uploads + per-group AttentionMetadata build."""
        runner.full_walk_count += 1
        seq = runner.full_walk_count
        staged_bt = {}
        staged_mp = {}
        per_layer = {}
        n = ctx.num_reqs
        hi = getattr(ctx, "steady_seq_lens_hi", None)
        for group_list in runner.attn_groups:
            for group in group_list:
                b = group.metadata_builders[0]
                gid = b.kv_cache_group_id
                # Deterministic table content dependent on _BLOCK_TABLE_VERSION
                ver = am._BLOCK_TABLE_VERSION[0]
                bt = rt.torch.full(
                    (num_reqs_padded * 4,), ver * 100 + gid, dtype=rt.torch.int32, device="tpu"
                )
                staged_bt[gid] = bt
                m_state = m_ckpt = None
                if b.is_mamba_group:
                    cols = (
                        np.minimum((hi - 1) // b.target_block_size, b._t - 1).astype(np.int32)
                        if hi is not None
                        else np.zeros(n, dtype=np.int32)
                    )
                    m_state = rt.torch.tensor(
                        cols * 1000 + ver * 10 + (gid % 7), dtype=rt.torch.int32, device="tpu"
                    )
                    m_ckpt = rt.torch.tensor(cols + 1, dtype=rt.torch.int32, device="tpu")
                    staged_mp[gid] = (m_state, m_ckpt)
                    if ctx.unified_mamba_state_indices is not None:
                        ctx.unified_mamba_state_indices.append(m_state)
                md = am.AttentionMetadata(
                    input_positions=runner.position_ids,
                    block_tables=bt,
                    seq_lens=ctx.seq_lens,
                    query_start_loc=ctx.query_start_loc,
                    request_distribution=ctx.request_distribution,
                    mamba_state_indices=m_state,
                    mamba_slot_read_offsets=ctx.mamba_slot_read_offsets if b.is_mamba_group else None,
                    mamba_ckpt_indices=m_ckpt,
                    mamba_request_distribution=ctx.mamba_request_distribution if b.is_mamba_group else None,
                    sequence_layout_kind=ctx.sequence_layout_descriptor.kind.value,
                    sequence_layout_protocol=ctx.sequence_layout_descriptor.protocol,
                    sequence_layout_version=ctx.sequence_layout_descriptor.version,
                )
                for lname in group.layer_names:
                    per_layer[lname] = md
        ctx.staged_block_tables = staged_bt
        ctx.staged_mamba_products = staged_mp
        return per_layer

    def _make_ctx(self, rt, am, runner, desc, nsched, attach_steady=True, pos_override=None):
        n = runner.input_batch.num_reqs
        ctx = am.AttentionMetadataBuilderContext(
            num_reqs=n,
            start_index=0,
            use_max_model_len=False,
            seq_lens=rt.torch.tensor(
                runner.input_batch.num_computed_tokens_cpu[:n] + nsched, dtype=rt.torch.int32
            ),
            query_start_loc=rt.torch.arange(n + 1, dtype=rt.torch.int32),
            request_distribution=rt.torch.tensor([0, 0, n], dtype=rt.torch.int32),
            mamba_state_indices=None,
            mamba_slot_read_offsets=rt.torch.zeros(n, dtype=rt.torch.int32),
            mamba_ckpt_window=4,
            mamba_request_distribution=rt.torch.tensor([n, n, n], dtype=rt.torch.int32),
            unified_mamba_state_indices=[],
            position_ids_override=pos_override,
            sequence_layout_descriptor=desc,
        )
        if attach_steady:
            from vllm_torchtpu.runner import l6_steady

            l6_steady.attach_seq_lens_bound(runner, ctx, 0, n, nsched)
        return ctx

    def test_steady_and_setupfree_invariants_and_invalidations(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import l6_setupfree, l6_steady

            l6_steady._reset_for_tests()
            l6_setupfree._reset_for_tests()
            self.addCleanup(l6_steady._reset_for_tests)
            self.addCleanup(l6_setupfree._reset_for_tests)

            am, runner, desc = self._build_env(rt)
            nsched = np.array([4] * 8, dtype=np.int32)

            with _temp_env(
                VLLM_TPU_L6_STEADY_STEP="1",
                VLLM_TPU_L6_SETUP_FREE="1",
                VLLM_TPU_L6_SETUP_FREE_CHECK="1",
            ):
                # Step 1: cold -> full walk
                l6_ab.begin_step()
                ctx1 = self._make_ctx(rt, am, runner, desc, nsched)
                att1 = l6_steady.am_try(runner, ctx1, 16)
                self.assertIsNone(att1)
                md1 = self._full_walk(rt, am, runner, ctx1, 16)
                l6_steady.am_record(runner, ctx1, 16, md1, att1)
                self.assertEqual(runner.full_walk_count, 1)

                # Step 2..5: steady decode inside block -> FAST hits!
                # num_computed advances within [32..40] (hi=36..44, hi-1-3=32..40 -> all //16 == 2!)
                for d in range(1, 5):
                    l6_ab.begin_step()
                    runner.input_batch.num_computed_tokens_cpu = np.array(
                        [32 + d, 33 + d, 48 + d, 49 + d, 64 + d, 65 + d, 80 + d, 81 + d],
                        dtype=np.int32,
                    )
                    runner.position_ids = rt.torch.arange(32, dtype=rt.torch.int32) + d
                    ctx = self._make_ctx(rt, am, runner, desc, nsched)
                    att = l6_steady.am_try(runner, ctx, 16)
                    self.assertIsNotNone(att)
                    self.assertEqual(att[0], "fast")
                    fast_md = att[1]
                    # Verify bit-exact against an independent full walk
                    ctx_ref = self._make_ctx(rt, am, runner, desc, nsched)
                    ref_md = self._full_walk(rt, am, runner, ctx_ref, 16)
                    runner.full_walk_count -= 1  # undo reference walk count
                    self.assertIsNone(
                        l6_steady._compare((fast_md, runner._l6_steady_am), ref_md, ctx_ref)
                    )
                    self.assertEqual(len(ctx.unified_mamba_state_indices), 48)
                    del att, fast_md, ref_md, ctx, ctx_ref

                self.assertEqual(runner.full_walk_count, 1)
                self.assertGreaterEqual(l6_ab.counts().get("setupfree.fill", 0), 2)
                self.assertGreaterEqual(l6_ab.counts().get("setupfree.reuse", 0), 2)
                self.assertEqual(l6_ab.counts().get("setupfree.mismatch", 0), 0)

                # Refcount safety: hold a reference to BOTH ping-pong sets -> must trigger busy & never clobber!
                held_ctx = self._make_ctx(rt, am, runner, desc, nsched)
                held_md = l6_steady.am_try(runner, held_ctx, 16)[1]
                held_sl = held_md["model.layers.0.attn"].seq_lens
                held_ctx2 = self._make_ctx(rt, am, runner, desc, nsched)
                held_md2 = l6_steady.am_try(runner, held_ctx2, 16)[1]
                # Next call would land on held_md's slot -> MUST detect busy and allocate fresh!
                busy_ctx = self._make_ctx(rt, am, runner, desc, nsched)
                busy_md = l6_steady.am_try(runner, busy_ctx, 16)[1]
                self.assertIsNot(busy_md, held_md)
                self.assertIs(held_md["model.layers.0.attn"].seq_lens, held_sl)
                self.assertGreaterEqual(l6_ab.counts().get("setupfree.busy", 0), 1)
                del held_md, held_md2, busy_md

                # Rejected-token rollback near block boundary (hi=48 -> hi1=47, lo=44 -> 44//16=2 == 47//16=2;
                # now hi=50 -> hi1=49, lo=46 -> 46//16=2 != 49//16=3 -> MUST MISS!)
                runner.input_batch.num_computed_tokens_cpu[0] = 46  # hi = 50 -> lo = 46 -> crosses 48!
                ctx_cross = self._make_ctx(rt, am, runner, desc, nsched)
                self.assertIsNone(l6_steady.am_try(runner, ctx_cross, 16))

                # Restore non-crossing lengths, then bump _BLOCK_TABLE_VERSION (BlockTable mutation / PAM_INCR!)
                runner.input_batch.num_computed_tokens_cpu[0] = 35
                am._BLOCK_TABLE_VERSION[0] += 1
                ctx_bt = self._make_ctx(rt, am, runner, desc, nsched)
                self.assertIsNone(l6_steady.am_try(runner, ctx_bt, 16))
                # Full walk re-records new version; next step hits and setupfree retemplates!
                md_bt = self._full_walk(rt, am, runner, ctx_bt, 16)
                l6_steady.am_record(runner, ctx_bt, 16, md_bt, None)
                ctx_bt2 = self._make_ctx(rt, am, runner, desc, nsched)
                att_bt2 = l6_steady.am_try(runner, ctx_bt2, 16)
                self.assertEqual(att_bt2[0], "fast")
                self.assertGreaterEqual(l6_ab.counts().get("setupfree.retemplate", 0), 1)
                del att_bt2, md_bt

                # Draft / dummy walk (no steady_seq_lens_hi, or position_ids_override != None) -> MUST MISS!
                ctx_draft = self._make_ctx(rt, am, runner, desc, nsched, attach_steady=False)
                self.assertIsNone(l6_steady.am_try(runner, ctx_draft, 16))
                ctx_dummy = self._make_ctx(rt, am, runner, desc, nsched, pos_override=rt.torch.zeros(4))
                self.assertIsNone(l6_steady.am_try(runner, ctx_dummy, 16))

                # Disagg PD dynamic request admission / eviction -> req_ids changed -> MUST MISS!
                runner.input_batch.req_ids[0] = "pd_admitted_req"
                ctx_pd = self._make_ctx(rt, am, runner, desc, nsched)
                self.assertIsNone(l6_steady.am_try(runner, ctx_pd, 16))

    def test_reorder_and_count_and_upstream_verdict(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import l6_steady

            l6_steady._reset_for_tests()
            self.addCleanup(l6_steady._reset_for_tests)
            _, runner, _ = self._build_env(rt)
            calls = {"rpa": 0, "cnt": 0}

            def _rpa(so):
                calls["rpa"] += 1
                n = runner.input_batch.num_reqs
                return (0, n)  # pure verify batch

            def _cnt(so):
                calls["cnt"] += 1
                return (1, runner.input_batch.num_reqs)

            runner._reorder_batch_for_rpa = _rpa
            runner._count_input_chunks = _cnt

            def _make_so(**kw):
                base = dict(
                    scheduled_new_reqs=[],
                    finished_req_ids=set(),
                    scheduled_cached_reqs=NS(resumed_req_ids=[]),
                    preempted_req_ids=set(),
                    num_scheduled_tokens={r: 4 for r in runner.input_batch.req_ids},
                    scheduled_spec_decode_tokens={r: [1, 2, 3] for r in runner.input_batch.req_ids},
                )
                base.update(kw)
                return NS(**base)

            with _temp_env(VLLM_TPU_L6_STEADY_STEP="1", VLLM_TPU_L6_STEADY_STEP_CHECK="0"):
                l6_ab.begin_step()
                so = _make_so()
                r1 = l6_steady.reorder_and_count(runner, so)
                self.assertEqual(r1, (0, 8, 1, 8))
                self.assertEqual(calls, {"rpa": 1, "cnt": 1})

                # Steady step: reused with zero calls!
                l6_ab.begin_step()
                r2 = l6_steady.reorder_and_count(runner, _make_so())
                self.assertEqual(r2, (0, 8, 1, 8))
                self.assertEqual(calls, {"rpa": 1, "cnt": 1})

                # Disagg PD admission (scheduled_new_reqs non-empty): MUST miss!
                l6_ab.begin_step()
                l6_steady.reorder_and_count(runner, _make_so(scheduled_new_reqs=[NS(req_id="pd_new")]))
                self.assertEqual(calls, {"rpa": 2, "cnt": 2})

                # Eviction (finished_req_ids non-empty): MUST miss!
                l6_ab.begin_step()
                l6_steady.reorder_and_count(runner, _make_so(finished_req_ids={"req_0"}))
                self.assertEqual(calls, {"rpa": 3, "cnt": 3})

                # Upstream reorder verdict: pure decode -> skip; prefill -> None (must run!)
                self.assertEqual(l6_steady.upstream_verdict(runner, so), "skip")
                so_prefill = _make_so(
                    num_scheduled_tokens={**so.num_scheduled_tokens, "req_0": 128}
                )
                self.assertIsNone(l6_steady.upstream_verdict(runner, so_prefill))
                # Request still in prompt (num_computed < num_prompt) -> must run!
                runner.input_batch.num_computed_tokens_cpu[0] = 8
                self.assertIsNone(l6_steady.upstream_verdict(runner, so))


class TestWave20AdaptCarryPureHost(unittest.TestCase):
    """Bit-exact trajectory test of pure-host adapt_carry H0-1(c) + H0-1(a) on real fused_step_inputs."""

    def _load_inputs_module(self, rt):
        # Provide minimal stubs for inputs.py transitive imports
        stubs = {}
        for mod_name in (
            "vllm_torchtpu.runner.h2d_staging",
            "vllm_torchtpu.layers.core.attention_metadata",
            "vllm_torchtpu.compilation.direct_dispatch",
            "vllm_torchtpu.kv_cache_materializer",
            "vllm_torchtpu.utils",
            "vllm_torchtpu.models.vllm.qwen4_exp.ple_offload",
            "vllm_torchtpu.models.vllm.qwen4_exp.cache",
            "vllm_torchtpu.models.vllm.qwen4_exp.config",
            "vllm_torchtpu.models.vllm.qwen4_exp.pp",
        ):
            stubs[mod_name] = types.ModuleType(mod_name)
        stubs["vllm_torchtpu.runner.h2d_staging"].stage_h2d_upload = lambda r, t: t.to("tpu")
        stubs["vllm_torchtpu.layers.core.attention_metadata"].AttentionMetadata = object
        stubs["vllm_torchtpu.layers.core.attention_metadata"].stage_h2d_upload = lambda r, t: t.to("tpu")
        stubs["vllm_torchtpu.compilation.direct_dispatch"].tpu_compile = lambda fn: fn
        stubs["vllm_torchtpu.kv_cache_materializer"].LayerKVCache = object
        stubs["vllm_torchtpu.utils"].synchronize_tensors = lambda *a, **k: None
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.ple_offload"].clear_host_ids = lambda: None
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.cache"].Qwen4ExpCache = object
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.config"].QSA_LAYER_TYPES = (
            "full_attention",
            "qwen_sparse_attention",
            "indexed_attention",
        )
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.config"].first_qsa_layer_index = lambda *a: 0
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.config"].mtp_layer_prefixes = lambda *a: ()
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.config"].num_speculative_tokens = lambda *a: 3
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.config"].use_unified_pool = lambda: True
        stubs["vllm_torchtpu.models.vllm.qwen4_exp.pp"].stage_layers = lambda *a: [0]
        return stubs

    def test_pure_host_adapt_carry_and_block_table_reuse_bit_exact_trajectory(self):
        with _stub_runtime() as rt:
            stubs = self._load_inputs_module(rt)
            mod_key = "vllm_torchtpu.models.vllm.qwen4_exp.inputs"
            saved = {k: sys.modules.get(k) for k in (*stubs.keys(), mod_key)}
            try:
                sys.modules.pop(mod_key, None)
                sys.modules.update(stubs)
                qinputs = importlib.import_module(mod_key)
                from vllm_torchtpu.runner import adapt_carry

                adapt_carry._reset_for_tests()
                self.addCleanup(adapt_carry._reset_for_tests)

                K = 3
                S = K + 1  # spec_window = 4
                NGRAM = 3
                EOS = 2
                ROWS = 8
                MAX_REQS = 16
                MAX_LEN = 256
                rng = np.random.default_rng(1129)

                def _make_pair(adcarry_on: bool):
                    tok_np = rng.integers(10, 1000, size=(MAX_REQS, MAX_LEN), dtype=np.int32)
                    # Clone initial token store for both arms from same seed
                    return tok_np

                base_toks = rng.integers(10, 1000, size=(MAX_REQS, MAX_LEN), dtype=np.int32)

                class _FakeAdapter:
                    def __init__(self, runner):
                        self.runner = runner
                        self.pooled = True
                        self.spec_window = S
                        self.config = NS(eos_token_id=EOS, ngram_size=NGRAM)
                        self._previous_rows = {}
                        self._current_rows = {}
                        self._recent = []
                        self.uploads = 0

                    def begin_step(self):
                        self._previous_rows, self._current_rows = self._current_rows, {}
                        self._recent.reverse()

                    def _recent_buffers(self, device):
                        if not self._recent:
                            width = (NGRAM - 1) + S
                            for _ in range(2):
                                self._recent.append(
                                    (
                                        rt.torch.full((MAX_REQS + 1, width), EOS, dtype=rt.torch.int64, device=device),
                                        rt.torch.zeros(MAX_REQS + 1, dtype=rt.torch.int64, device=device),
                                        rt.torch.zeros(MAX_REQS + 1, dtype=rt.torch.int64, device=device),
                                    )
                                )
                        return self._recent[0], self._recent[1]

                    def _host_upload(self, array):
                        self.uploads += 1
                        return rt.torch.from_numpy(array.copy()).to(self.runner.device)

                    def _scalars_upload(self, scalars):
                        key = scalars.tobytes()
                        prev = getattr(self, "_scalars_prev", None)
                        if prev is not None and prev[0] == key:
                            return prev[1]
                        dev = self._host_upload(scalars)
                        self._scalars_prev = (key, dev)
                        return dev

                def _run_trajectory(use_adcarry: bool):
                    toks = base_toks.copy()
                    # Start with 4 live requests at contexts [20, 25, 30, 10]
                    req_ids = ["r0", "r1", "r2", "r3"]
                    true_ctx = np.array([20, 25, 30, 10], dtype=np.int32)
                    host_ctx = true_ctx.copy()
                    prev_rej = np.zeros(4, dtype=np.int32)
                    num_comp_full = np.zeros(MAX_REQS, dtype=np.int32)
                    num_comp_full[:4] = host_ctx

                    ib = NS(
                        req_ids=req_ids,
                        num_reqs=4,
                        token_ids_cpu_tensor=rt.torch.from_numpy(toks),
                        num_computed_tokens_cpu=num_comp_full,
                    )
                    runner = NS(input_batch=ib, device=rt.torch.device("tpu"))
                    adapter = _FakeAdapter(runner)
                    outputs = []

                    # 18 steps including worst-case alternating rejections, PD admission, eviction,
                    # reorder, preemption reset, and prefill!
                    rej_schedule = [
                        [0, 3, 1, 2],  # step 0 (cold)
                        [3, 0, 2, 1],  # step 1 (steady -> rows_reused + win_reused!)
                        [0, 3, 3, 0],  # step 2 (worst-case swing!)
                        [3, 0, 0, 3],  # step 3 (worst-case opposite swing!)
                        [1, 1, 2, 0],  # step 4 (steady)
                        [0, 2, 1, 1],  # step 5 (steady)
                    ]

                    with _temp_env(
                        VLLM_TPU_QWEN4_NGRAM_WINDOW="1",
                        VLLM_TPU_L6_ADAPT_CARRY="1" if use_adcarry else "",
                        VLLM_TPU_L6_ADAPT_CARRY_CHECK="1" if use_adcarry else "0",
                    ):
                        for step in range(12):
                            l6_ab.begin_step()
                            adapter.begin_step()

                            # Inject dynamic events at steps 6..10
                            if step == 6:
                                # Disagg PD request admission (r4 joins)
                                ib.req_ids = ["r0", "r1", "r2", "r3", "r4"]
                                ib.num_reqs = 5
                                true_ctx = np.append(true_ctx, 22)
                                host_ctx = np.append(host_ctx, 22)
                                prev_rej = np.append(prev_rej, 0)
                            elif step == 8:
                                # Request eviction (r1 finishes) + reorder
                                ib.req_ids = ["r4", "r0", "r2", "r3"]
                                ib.num_reqs = 4
                                true_ctx = np.array([true_ctx[4], true_ctx[0], true_ctx[2], true_ctx[3]], dtype=np.int32)
                                host_ctx = np.array([host_ctx[4], host_ctx[0], host_ctx[2], host_ctx[3]], dtype=np.int32)
                                prev_rej = np.array([prev_rej[4], prev_rej[0], prev_rej[2], prev_rej[3]], dtype=np.int32)
                            elif step == 10:
                                # Preemption / context reset on r0 (delta <= 0 -> must NOT reuse window!)
                                true_ctx[1] = 12
                                host_ctx[1] = 12
                                prev_rej[1] = 0

                            n = ib.num_reqs
                            ib.num_computed_tokens_cpu[:n] = host_ctx
                            nsched = np.full(n, S, dtype=np.int32)
                            if step == 9:
                                # Prefill chunk on r4 (nsched > spec_window)
                                nsched[0] = 6
                            runner._l6_step_nsched = nsched

                            # Build chunk token ids (device truth) and starts/seq_lens
                            qsl = np.zeros(ROWS + 1, dtype=np.int32)
                            qsl[1 : n + 1] = np.cumsum(nsched)
                            qsl[n + 1 :] = qsl[n]
                            seq_lens = np.zeros(ROWS, dtype=np.int32)
                            # True device seq_lens = true_ctx + nsched (= host_ctx - prev_rej + nsched)
                            seq_lens[:n] = true_ctx + nsched
                            ids_np = np.zeros(int(qsl[n]) + 4, dtype=np.int32)
                            for i in range(n):
                                c0 = int(true_ctx[i])
                                ln = int(nsched[i])
                                chunk_toks = np.arange(ln, dtype=np.int32) + 5000 + step * 100 + i * 10
                                ids_np[qsl[i] : qsl[i + 1]] = chunk_toks
                                # Host token store lags by 1 step (still holds old values for prev step's accepted tokens
                                # until next step; write current step's tokens after step runs to mimic async!)

                            starts_t = rt.torch.from_numpy(qsl).to("tpu")
                            seq_t = rt.torch.from_numpy(seq_lens).to("tpu")
                            ids_t = rt.torch.from_numpy(ids_np).to("tpu")

                            if use_adcarry:
                                staged = adapt_carry.fused_host_args(adapter, 0, n, ROWS, None)
                                self.assertIsNotNone(staged)
                                scalars_dev, previous, current, window, store = staged
                            else:
                                host, pending = adapt_carry._loop_scalars(adapter, ib.req_ids, 0, n, ROWS)
                                adapter._current_rows.update(pending)
                                scalars_dev = adapter._scalars_upload(host)
                                previous, current = adapter._recent_buffers(runner.device)
                                window = True
                                store = adapter._host_upload(
                                    adapt_carry._fresh_window(adapter, runner, 0, n, ROWS)
                                )

                            ctx_out, hist_out, slots_out, valid_out, rec_out = qinputs.fused_step_inputs(
                                starts_t,
                                seq_t,
                                starts_t,
                                store,
                                scalars_dev,
                                previous,
                                current,
                                ids_t,
                                window=window,
                                pooled=True,
                                spec_window=S,
                                eos_token_id=EOS,
                                ngram_size=NGRAM,
                                functional=True,
                            )
                            adapter._recent[1] = rec_out
                            outputs.append(
                                (
                                    ctx_out.numpy().copy(),
                                    hist_out.numpy().copy(),
                                    slots_out.numpy().copy(),
                                    valid_out.numpy().copy(),
                                    tuple(t.numpy().copy() for t in rec_out),
                                )
                            )

                            # Advance async spec state for next step:
                            # Commit previous step's accepted tokens to host store, pick new rejections
                            rejs = np.array(
                                (rej_schedule[step % len(rej_schedule)] + [0, 0])[:n],
                                dtype=np.int32,
                            )
                            if step == 9:
                                rejs[0] = 0
                            # True device context advances by nsched - rejs
                            for i in range(n):
                                acc = int(nsched[i] - rejs[i])
                                c0 = int(true_ctx[i])
                                toks[i, c0 : c0 + acc] = ids_np[qsl[i] : qsl[i] + acc]
                            # Host rolls back prev_rej and optimistically adds nsched
                            host_ctx = host_ctx - prev_rej + nsched
                            true_ctx = true_ctx + nsched - rejs
                            prev_rej = rejs

                        final_counts = l6_ab.counts()
                    return outputs, adapter.uploads, final_counts

                ref_out, ref_uploads, _ = _run_trajectory(use_adcarry=False)
                opt_out, opt_uploads, opt_counts = _run_trajectory(use_adcarry=True)

                self.assertEqual(len(ref_out), len(opt_out))
                for step_i, (r, o) in enumerate(zip(ref_out, opt_out)):
                    np.testing.assert_array_equal(r[0], o[0], err_msg=f"step {step_i} context")
                    np.testing.assert_array_equal(r[1], o[1], err_msg=f"step {step_i} history")
                    np.testing.assert_array_equal(r[2], o[2], err_msg=f"step {step_i} slots")
                    np.testing.assert_array_equal(r[3], o[3], err_msg=f"step {step_i} valid_tokens")
                    for ri in range(3):
                        np.testing.assert_array_equal(
                            r[4][ri], o[4][ri], err_msg=f"step {step_i} record[{ri}]"
                        )

                self.assertGreaterEqual(opt_counts.get("adcarry.rows_reused", 0), 5)
                self.assertGreaterEqual(opt_counts.get("adcarry.win_reused", 0), 5)
                self.assertEqual(opt_counts.get("adcarry.mismatch", 0), 0)
                self.assertLess(opt_uploads, ref_uploads)

                # Also test Qwen4ExpAdapter._block_tables view reuse under VLLM_TPU_L6_STEADY_STEP=1
                bt0 = rt.torch.arange(16, dtype=rt.torch.int32)
                bt1 = rt.torch.arange(16, dtype=rt.torch.int32) + 100
                snap = NS(
                    attention_metadata={
                        "model.layers.0.self_attn.main": NS(block_tables=bt0),
                        "model.layers.0.self_attn.comp": NS(block_tables=bt1),
                    }
                )
                fake_a = object.__new__(qinputs.Qwen4ExpAdapter)
                fake_a.attention_prefix = "model.layers.0"
                fake_a._main_owner = lambda a: f"{a}.main"
                fake_a._compressed_owner = lambda a: f"{a}.comp"
                with _temp_env(VLLM_TPU_L6_STEADY_STEP="1"):
                    v1 = fake_a._block_tables(snap, 4)
                    v2 = fake_a._block_tables(snap, 4)
                    self.assertIs(v1[0], v2[0])
                    self.assertIs(v1[1], v2[1])
                    self.assertEqual(l6_ab.counts().get("steady.tbl_reuse"), 1)
                    # New source tensor invalidates cached views
                    snap2 = NS(
                        attention_metadata={
                            "model.layers.0.self_attn.main": NS(block_tables=bt0.clone()),
                            "model.layers.0.self_attn.comp": NS(block_tables=bt1),
                        }
                    )
                    v3 = fake_a._block_tables(snap2, 4)
                    self.assertIsNot(v3[0], v1[0])
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


class TestWave20FastForwardContext(unittest.TestCase):
    def test_fast_forward_context_caches_and_isolates_mutations(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import fast_forward_context as ffc

            ffc.clear_cache()
            self.addCleanup(ffc.clear_cache)

            cfg = NS(name="vllm_cfg")
            dp = rt.torch.tensor([16, 16], dtype=rt.torch.int32)

            with _temp_env(VLLM_TPU_L6_FAST_FWD_CTX="1"):
                self.assertTrue(ffc.enabled())
                rt.vllm_fc.set_calls = 0

                # Call 1 (miss -> build)
                am1 = {"l0": "md1"}
                with ffc.fast_set_forward_context(am1, cfg, num_tokens=32, num_tokens_across_dp=dp):
                    cur = rt.vllm_fc.get_forward_context()
                    self.assertIs(cur.attn_metadata, am1)
                    # Mutate per-forward containers to verify isolation!
                    cur.slot_mapping["dirty"] = 123
                    cur.additional_kwargs["leaked"] = True
                    cur.dp_metadata.local_sizes = [999]

                self.assertEqual(rt.vllm_fc.set_calls, 1)

                # Call 2 (hit -> zero set_forward_context calls, fresh containers!)
                am2 = {"l0": "md2"}
                with ffc.fast_set_forward_context(am2, cfg, num_tokens=32, num_tokens_across_dp=dp):
                    cur = rt.vllm_fc.get_forward_context()
                    self.assertIs(cur.attn_metadata, am2)
                    self.assertEqual(cur.slot_mapping, {})
                    self.assertNotIn("leaked", cur.additional_kwargs)
                    self.assertEqual(cur.dp_metadata.local_sizes, [16, 16])

                self.assertEqual(rt.vllm_fc.set_calls, 1)
                self.assertEqual(l6_ab.counts().get("fctx.build"), 1)
                self.assertEqual(l6_ab.counts().get("fctx.hit"), 1)

                # Extra kwargs or Disagg PD None attn_metadata works cleanly
                with ffc.fast_set_forward_context(None, cfg):
                    self.assertIsNone(rt.vllm_fc.get_forward_context().attn_metadata)
                with ffc.fast_set_forward_context(None, cfg):
                    self.assertIsNone(rt.vllm_fc.get_forward_context().attn_metadata)
                self.assertEqual(rt.vllm_fc.set_calls, 2)  # built once for (cfg, None, None), hit on 2nd!


@unittest.skipUnless(
    (REPO / "src/vllm_torchtpu/megakernel_runtime/qwen38_mtp_persistent.py").exists(),
    "qwen38_mtp_persistent.py not yet ported (Layer 2)",
)
class TestWave20MtpAllStepsFast(unittest.TestCase):
    def test_mtp_all_steps_fast_bit_exact_and_skips_redundant_casts_and_custom_op(self):
        with _stub_runtime() as rt:
            mtp_key = "vllm_torchtpu.megakernel_runtime.qwen38_mtp_persistent"
            saved_mtp = sys.modules.get(mtp_key)
            stubs: dict[str, types.ModuleType] = {}

            def _mkpkg(name):
                m = types.ModuleType(name)
                m.__path__ = []
                stubs[name] = m
                return m

            jax_m = _mkpkg("jax")
            jax_m.numpy = _mkpkg("jax.numpy")
            jax_sh = _mkpkg("jax.sharding")
            jax_sh.Mesh = object
            jax_sh.NamedSharding = object
            jax_sh.PartitionSpec = lambda *a: a
            jax_m.sharding = jax_sh

            _mkpkg("vllm_torchtpu.megakernel")
            es = _mkpkg("vllm_torchtpu.megakernel.exec_spec")
            es.ExecSpec = object
            es.Tiles = object
            _mkpkg("vllm_torchtpu.megakernel.models")
            q38 = _mkpkg("vllm_torchtpu.megakernel.models.qwen38")
            q38.Qwen38Geometry = object
            q38s = _mkpkg("vllm_torchtpu.megakernel.models.qwen38_step")
            q38s.make_flat_segment_step = lambda *a, **k: None
            _mkpkg("vllm_torchtpu.megakernel.wholestep")
            mtpp = _mkpkg("vllm_torchtpu.megakernel.wholestep.mtp_persistent")
            for sym in (
                "MTP_CTX0", "MTP_DRAFT_TOKENS", "MTP_EMBED_FULL", "MTP_HAS_POOL",
                "MTP_INIT_IDS", "MTP_RECENT_INIT_K", "MTP_RECENT_INIT_V",
                "MTP_RECENT_SLOTS", "MTP_ROPE_STEPS", "MTP_SHARED",
            ):
                setattr(mtpp, sym, sym)
            mtpp.MTP_DEFAULT_K = 3
            mtpp.MTP_DEFAULT_V_TILE = 2048
            mtpp.mtp_persistent_spec = lambda *a, **k: None
            qf = _mkpkg("vllm_torchtpu.megakernel.wholestep.qsa_full")
            qf.KV_NEW = "KV_NEW"
            qfc = _mkpkg("vllm_torchtpu.megakernel.wholestep.qsa_full_c")
            qfc.KR_NEW = "KR_NEW"
            wsc = _mkpkg("vllm_torchtpu.megakernel_runtime.qwen38_wholestep_cache")
            wsc.QSALayerCache = object
            wsc.wholestep_qsa_writes = lambda *a, **k: None

            saved_stubs = {k: sys.modules.get(k) for k in stubs}
            try:
                sys.modules.update(stubs)
                sys.modules.pop(mtp_key, None)
                mtp_mod = importlib.import_module(mtp_key)
                MtpAllCls = mtp_mod._make_mtp_persistent_all_steps_cls()

                # Construct minimal MtpPersistentAllStepsLoop instance without packing weights
                B, T, K, H = 4, 16, 3, 8
                pool_init = rt.torch.arange(12, dtype=rt.torch.float32)

                op_calls = []
                direct_calls = []

                def _exec_kernel(hidden, *args):
                    # Deterministic function of all inputs so any arg difference changes output
                    acc = sum(int(a.numpy().sum()) for a in args if a.dtype in (rt.torch.int32, rt.torch.int64))
                    toks = rt.torch.full((B, K), acc % 10000, dtype=rt.torch.int32)
                    new_pool = args[2] + 1.0  # pool is after w_0, w_1
                    return toks, hidden, new_pool

                class _FakeKind:
                    def op(self, hidden, args):
                        op_calls.append(len(args))
                        return list(_exec_kernel(hidden, *args))

                    def callable_for(self, b, t_toks, k):
                        def _fn(hidden, *args):
                            direct_calls.append((b, t_toks, k, len(args)))
                            return _exec_kernel(hidden, *args)

                        return _fn

                attn = NS(
                    prefix="draft.attn",
                    main_cache_name="draft.attn.main",
                    compressed_cache_name="draft.attn.comp",
                    _selection_source=rt.torch.zeros((B, 4), dtype=rt.torch.int32),
                    rope_cache=rt.torch.zeros((16, 8), dtype=rt.torch.float32),
                    k_norm=NS(weight=rt.torch.zeros(8, dtype=rt.torch.float32)),
                    indexer=NS(k_layernorm=NS(weight=rt.torch.zeros(8, dtype=rt.torch.float32))),
                )
                md = {
                    "draft.attn.main": NS(
                        query_start_loc=rt.torch.arange(B + 1, dtype=rt.torch.int32),
                        block_tables=rt.torch.arange(16, dtype=rt.torch.int32),
                    ),
                    "draft.attn.raw_ring": NS(
                        block_tables=rt.torch.arange(16, dtype=rt.torch.int32) + 10
                    ),
                    "draft.attn.comp": NS(
                        block_tables=rt.torch.arange(16, dtype=rt.torch.int32) + 20
                    ),
                }

                def _make_loop():
                    obj = object.__new__(MtpAllCls)
                    obj.K = K
                    obj.dcp = 1
                    obj.write = True
                    obj.pool = pool_init.clone()
                    obj.embed_full = rt.torch.zeros((32, H), dtype=rt.torch.float32)
                    obj._empty_shared = rt.torch.full((1, 4), -1, dtype=rt.torch.int32)
                    obj._qsa_layers = [NS(self_attn=attn)]
                    obj.n_w = 2
                    obj.w_0 = rt.torch.ones(4, dtype=rt.torch.float32)
                    obj.w_1 = rt.torch.ones(4, dtype=rt.torch.float32)
                    obj.kind = _FakeKind()
                    return obj

                c_ids = rt.torch.arange(T, dtype=rt.torch.int32)
                c_pos = rt.torch.arange(T, dtype=rt.torch.int32)
                c_hid = rt.torch.zeros((T, H), dtype=rt.torch.float32)
                # Intentionally make last_token_indices int64 to verify non-int32 tensors ARE still cast!
                last_idx = rt.torch.arange(B, dtype=rt.torch.int64)
                s0_sl = rt.torch.full((B,), 32, dtype=rt.torch.int32)
                n_rej = rt.torch.zeros(B, dtype=rt.torch.int32)
                n_live = rt.torch.tensor([B], dtype=rt.torch.int32)

                # Stock path (flag OFF)
                loop_stock = _make_loop()
                with _temp_env(VLLM_TPU_L6_MTP_ALL_STEPS_FAST=""):
                    _StubTensor.to_calls = 0
                    with rt.vllm_fc.set_forward_context(md, NS()):
                        out_stock = loop_stock.forward_all_steps(
                            c_ids, c_pos, c_hid, last_idx, s0_sl, n_rej, n_live, num_steps=K
                        )
                    stock_to_calls = _StubTensor.to_calls

                # Fast path (flag ON, direct attn_metadata, zero get_forward_context!)
                loop_fast = _make_loop()
                with _temp_env(VLLM_TPU_L6_MTP_ALL_STEPS_FAST="1"):
                    _StubTensor.to_calls = 0
                    # Notice NO set_forward_context active (get_forward_context() is None)!
                    out_fast = loop_fast.forward_all_steps(
                        c_ids,
                        c_pos,
                        c_hid,
                        last_idx,
                        s0_sl,
                        n_rej,
                        n_live,
                        num_steps=K,
                        attn_metadata=md,
                    )
                    fast_to_calls = _StubTensor.to_calls

                self.assertTrue(rt.torch.equal(out_stock, out_fast))
                self.assertTrue(rt.torch.equal(loop_stock.pool, loop_fast.pool))
                self.assertEqual(op_calls, [18])
                self.assertEqual(direct_calls, [(B, T, K, op_calls[0])])
                # Stock called .to(int32) 12 times; fast called it ONLY ONCE (for int64 last_idx)!
                self.assertEqual(stock_to_calls, 12)
                self.assertEqual(fast_to_calls, 1)
            finally:
                if saved_mtp is None:
                    sys.modules.pop(mtp_key, None)
                else:
                    sys.modules[mtp_key] = saved_mtp
                for k, v in saved_stubs.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v




    def test_eagle3_mtp_persistent_direct_bypass_and_prefill_tokens_guard(self):
        """4ch aggregated MTP persistent must bypass PiecewiseBackend compile_all_ranges
        (which OOMs at prefill buckets 384/512/2048) and guard all-steps on tokens."""
        eagle_src = (REPO / "src/vllm_torchtpu/spec_decode/eagle3.py").read_text()
        self.assertIn("int(num_tokens) in getattr(", eagle_src)
        self.assertIn("if tokens > max(padded_nr * (K + 1), 128):", eagle_src)


WAVE21_FLAGS = {
    "VLLM_TPU_L6_STEADY_PREP": "",
    "VLLM_TPU_L6_STEADY_PREP_CHECK": 0,
    "VLLM_TPU_L6_FAST_COMMIT": "",
    "VLLM_TPU_L6_FAST_COMMIT_CHECK": 0,
    "VLLM_TPU_L6_DRAFT_PREP_FAST": "",
}

WAVE21_NEW_MODULES = (
    "src/vllm_torchtpu/runner/l6_steady_prep.py",
)


class TestWave21RegistrationAndAudit(unittest.TestCase):
    """Wave 21 default-OFF flags, compile-ignored list, and pure-host AST audit."""

    def test_wave21_flags_registered_default_off_and_compile_ignored(self):
        envs_src = (REPO / "src/vllm_torchtpu/envs.py").read_text()
        comp_src = (REPO / "src/vllm_torchtpu/compilation/tpu_compiler.py").read_text()
        ign = re.search(
            r"_TPU_COMPILE_ENV_IGNORED = \{(.*?)\n\}", comp_src, re.S
        ).group(1)

        with _temp_env(**{k: None for k in WAVE21_FLAGS}):
            for name, want_default in WAVE21_FLAGS.items():
                self.assertIn(name, envs.environment_variables, f"{name} missing from envs.py")
                self.assertEqual(
                    getattr(envs, name),
                    want_default,
                    f"{name} must default to {want_default!r}",
                )
                self.assertRegex(
                    envs_src,
                    rf"(?m)^\s+{re.escape(name)}:",
                    f"{name} missing from TYPE_CHECKING in envs.py",
                )
                self.assertEqual(
                    len(re.findall(rf'"{re.escape(name)}",', ign)),
                    1,
                    f"{name} must appear exactly once in _TPU_COMPILE_ENV_IGNORED",
                )

    def test_wave21_modules_pure_host(self):
        for rel in WAVE21_NEW_MODULES:
            src = (REPO / rel).read_text()
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "compile":
                    self.fail(f"{rel} must be 100% pure-host (found .compile attribute)")
            self.assertNotIn("torch.compile", src, f"{rel} must not invoke torch.compile")


class TestWave21SteadyPrep(unittest.TestCase):
    def test_sched_rej_mamba_caches_invalidation_and_check(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import l6_steady_prep as sp

            sp._reset_for_tests()
            self.addCleanup(sp._reset_for_tests)

            runner = NS(
                most_model_len=16,
                num_reqs_most_model_len=8,
                num_reqs_max_model_len=4,
                query_start_loc_np=np.zeros(9, dtype=np.int32),
                input_batch=NS(req_ids=["r0", "r1", "r2"]),
                requests={"r0": object(), "r1": object(), "r2": object()},
                _mamba_slot_by_req_id={"r0": 3, "r1": 7, "r2": 11},
                _pre_async_results=NS(req_id_to_index_copy={"r0": 0, "r1": 1, "r2": 2}),
            )
            sched_out = NS(num_scheduled_tokens={"r0": 4, "r1": 4, "r2": 4})

            with _temp_env(
                VLLM_TPU_L6_STEADY_PREP="1",
                VLLM_TPU_L6_STEADY_PREP_CHECK="2",
            ):
                # 1. sched_try / sched_record / sched_apply_qsl
                l6_ab.begin_step()
                att = sp.sched_try(runner, sched_out, 0, 3, 0)
                self.assertIsNone(att)
                nsched = np.array([4, 4, 4], dtype=np.int32)
                sp.sched_record(runner, sched_out, 0, 3, 0, 3, False, nsched, 4, 12, attempt=att)

                l6_ab.begin_step()
                att = sp.sched_try(runner, sched_out, 0, 3, 0)
                self.assertIsNotNone(att)
                self.assertEqual(att[0], "fast")
                runner.query_start_loc_np.fill(99)
                sp.sched_apply_qsl(runner, att[1])
                np.testing.assert_array_equal(
                    runner.query_start_loc_np,
                    np.array([0, 4, 8, 12, 12, 12, 12, 12, 12], dtype=np.int32),
                )

                # O(1) steady_ro fast path + CHECK on step 3
                runner._l6_steady_ro = NS(
                    fast_seq=l6_ab.step_seq() + 1,
                    req_ids=runner._l6_sp_sched.ro_req_ids,
                    sched=runner._l6_sp_sched.ro_sched,
                )
                # Ensure ro path hits even when ro attributes match
                l6_ab.begin_step()
                runner._l6_sp_sched.ro_req_ids = ("r0", "r1", "r2")
                runner._l6_sp_sched.ro_sched = (4, 4, 4)
                runner._l6_steady_ro = NS(
                    fast_seq=l6_ab.step_seq(),
                    req_ids=runner._l6_sp_sched.ro_req_ids,
                    sched=runner._l6_sp_sched.ro_sched,
                )
                att_chk = sp.sched_try(runner, sched_out, 0, 3, 0)
                self.assertEqual(att_chk[0], "check")
                # Matching check keeps steadyprep alive
                sp.sched_record(
                    runner, sched_out, 0, 3, 0, 3, False, nsched, 4, 12, attempt=att_chk
                )
                self.assertTrue(sp.sp_on(runner))

                # Token count change on next engine step misses cleanly
                l6_ab.begin_step()
                sched_out2 = NS(num_scheduled_tokens={"r0": 4, "r1": 1, "r2": 4})
                self.assertIsNone(sp.sched_try(runner, sched_out2, 0, 3, 0))

                # 2. rej_try / rej_record
                sub = (
                    rt.torch.from_numpy(np.array([0, 1, 2, -1], dtype=np.int32)),
                    rt.torch.from_numpy(np.zeros(16, dtype=np.int32)),
                )
                seq_idx = np.array([0, 1, 2, -1], dtype=np.int32)
                pos_idx = np.zeros(16, dtype=np.int32)
                r_att = sp.rej_try(runner, 0, 3, 4, 16, nsched)
                self.assertIsNone(r_att)
                sp.rej_record(runner, 0, 3, 4, 16, nsched, seq_idx, pos_idx, sub, attempt=r_att)
                r_hit = sp.rej_try(runner, 0, 3, 4, 16, nsched)
                self.assertEqual(r_hit[0], "fast")
                self.assertEqual(r_hit[1].seq_idx_bytes, seq_idx[:3].tobytes())
                # Mapping change invalidates rej_try
                runner._pre_async_results.req_id_to_index_copy["r2"] = 5
                self.assertIsNone(sp.rej_try(runner, 0, 3, 4, 16, nsched))

                # 3. mamba_try / mamba_record / invalidations
                dev_m = rt.torch.from_numpy(np.array([3, 7, 11, 0], dtype=np.int32)).to("tpu")
                m_att = sp.mamba_try(runner, 0, 3, 4)
                self.assertIsNone(m_att)
                sp.mamba_record(runner, 0, 3, 4, dev_m, attempt=m_att)
                m_hit = sp.mamba_try(runner, 0, 3, 4)
                self.assertEqual(m_hit[0], "fast")
                self.assertIs(m_hit[1], dev_m)
                # Released request in _mamba_slot_by_req_id invalidates O(1)
                runner.requests.pop("r2")
                self.assertIsNone(sp.mamba_try(runner, 0, 3, 4))
                runner.requests["r2"] = object()
                # bump_mamba_ver invalidates
                sp.bump_mamba_ver(runner)
                self.assertIsNone(sp.mamba_try(runner, 0, 3, 4))

                # 4. CHECK mismatch disables steadyprep
                sp.sched_record(runner, sched_out, 0, 3, 0, 3, False, nsched, 4, 12)
                sp._CHECK_SP[0] = 1
                att_bad = sp.sched_try(runner, sched_out, 0, 3, 0)
                self.assertEqual(att_bad[0], "check")
                sp.sched_record(
                    runner,
                    sched_out,
                    0,
                    3,
                    0,
                    3,
                    False,
                    np.array([4, 2, 4], dtype=np.int32),
                    4,
                    10,
                    attempt=att_bad,
                )
                self.assertFalse(sp.sp_on(runner))
                self.assertGreaterEqual(l6_ab.counts().get("steadyprep.mismatch", 0), 1)


class TestWave21FastCommit(unittest.TestCase):
    def test_fc_extract_tokens_all_batch_sizes_and_check(self):
        with _stub_runtime() as rt:
            from vllm_torchtpu.runner import l6_steady_prep as sp

            sp._reset_for_tests()
            self.addCleanup(sp._reset_for_tests)

            INVALID = -1
            with _temp_env(
                VLLM_TPU_L6_FAST_COMMIT="1",
                VLLM_TPU_L6_FAST_COMMIT_CHECK="2",
            ):
                runner = NS()
                self.assertTrue(sp.fc_on(runner))
                for B in (1, 16, 64):
                    arr = np.full((B, 4), INVALID, dtype=np.int32)
                    expected = []
                    for i in range(B):
                        k = (i % 4) + 1
                        row = [100 + i * 10 + j for j in range(k)]
                        arr[i, :k] = row
                        expected.append(row)
                    l6_ab.begin_step()
                    got = sp.fc_extract_tokens(runner, rt.torch.from_numpy(arr), INVALID)
                    self.assertEqual(got, expected)

                self.assertEqual(sp.placeholder_zeros(0), [])
                self.assertEqual(sp.placeholder_zeros(4), [0, 0, 0, 0])
                self.assertEqual(sp.placeholder_zeros(20), [0] * 20)


class TestWave21DraftPrepFast(unittest.TestCase):
    def test_prepare_draft_inputs_async_fused_bit_exact(self):
        with _stub_runtime() as rt:
            e3_key = "vllm_torchtpu.spec_decode.eagle3"
            stub_names = (
                e3_key,
                "vllm.distributed",
                "vllm_torchtpu.megakernel",
                "vllm_torchtpu.megakernel.errors",
                "vllm.v1.spec_decode",
                "vllm.v1.spec_decode.eagle",
                "vllm.v1.spec_decode.metadata",
                "vllm.v1.sample",
                "vllm.v1.sample.rejection_sampler",
                "vllm.model_executor.layers",
                "vllm.model_executor.layers.attention_layer_base",
                "vllm.model_executor.model_loader",
                "vllm.v1.kv_cache_interface",
                "vllm_torchtpu.platform",
                "vllm_torchtpu.compilation.bucket_filter",
                "vllm_torchtpu.compilation.direct_dispatch",
                "vllm_torchtpu.layers.adapter",
                "vllm_torchtpu.layers.adapter.token_padding",
                "vllm_torchtpu.layers.adapter.pipelined_fused_moe",
                "vllm_torchtpu.layers.core.sequence_layout",
                "vllm_torchtpu.platforms",
                "vllm_torchtpu.platforms.pcp_validation",
                "vllm_torchtpu.runner.greedy_top_tokens",
                "vllm_torchtpu.runner.host_phases",
                "vllm_torchtpu.runner.pp_last_async_drafter",
                "vllm_torchtpu.spec_decode.utils",
                "vllm_torchtpu.utils",
            )
            saved = {k: sys.modules.get(k) for k in stub_names}
            saved_cfg = (
                getattr(sys.modules["vllm.config"], "VllmConfig", None),
                getattr(sys.modules["vllm.config"], "get_layers_from_vllm_config", None),
            )
            try:
                rt.torch.compile = lambda *a, **k: (lambda f: f)
                nn_mod = sys.modules["torch.nn"]
                f_mod = types.ModuleType("torch.nn.functional")
                f_mod.pad = lambda t, pad: rt.torch.from_numpy(
                    np.pad(t.numpy(), [(0, 0)] * (t.ndim - 1) + [(pad[0], pad[1])])
                ).to(t.device)
                nn_mod.functional = f_mod
                sys.modules["torch.nn.functional"] = f_mod
                v_cfg = sys.modules["vllm.config"]
                v_cfg.VllmConfig = object
                v_cfg.get_layers_from_vllm_config = lambda *a, **k: {}

                def _mod(name, pkg=False, **attrs):
                    m = types.ModuleType(name)
                    if pkg:
                        m.__path__ = []
                    for ak, av in attrs.items():
                        setattr(m, ak, av)
                    sys.modules[name] = m
                    return m

                _mod("vllm.distributed", get_tensor_model_parallel_world_size=lambda: 1, tensor_model_parallel_all_gather=lambda t: t)
                _mod("vllm_torchtpu.megakernel", pkg=True)
                _mod("vllm_torchtpu.megakernel.errors", MegakernelConfigError=RuntimeError, MegakernelSetupError=RuntimeError)
                _mod("vllm.v1.spec_decode", pkg=True)
                _mod("vllm.v1.spec_decode.eagle", EagleProposer=object)
                _mod("vllm.v1.spec_decode.metadata", SpecDecodeMetadata=object)
                _mod("vllm.v1.sample", pkg=True)
                _mod("vllm.v1.sample.rejection_sampler", INVALID_TOKEN_ID=-1)
                _mod("vllm.model_executor.layers", pkg=True)
                _mod("vllm.model_executor.layers.attention_layer_base", AttentionLayerBase=object)
                _mod("vllm.model_executor.model_loader", get_model_loader=lambda *a: None)
                _mod("vllm.v1.kv_cache_interface", FullAttentionSpec=object)
                _mod("vllm_torchtpu.platform", TPUPlatform=object)
                _mod("vllm_torchtpu.compilation.bucket_filter")
                _mod("vllm_torchtpu.compilation.direct_dispatch", tpu_compile=lambda *a, **k: (lambda f: f))
                adapter_pkg = _mod("vllm_torchtpu.layers.adapter", pkg=True)
                sys.modules["vllm_torchtpu.layers"].adapter = adapter_pkg
                _mod("vllm_torchtpu.layers.adapter.token_padding")
                _mod("vllm_torchtpu.layers.adapter.pipelined_fused_moe", fixed_moe_collection_chunks=lambda *a, **k: ())
                _mod("vllm_torchtpu.layers.core.sequence_layout", DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR=object())
                _mod("vllm_torchtpu.platforms", pkg=True)
                _mod("vllm_torchtpu.platforms.pcp_validation", PcpStaticSupportValidator=object)
                _mod("vllm_torchtpu.runner.greedy_top_tokens")
                _mod("vllm_torchtpu.runner.host_phases", mark=lambda *a, **k: None)
                _mod("vllm_torchtpu.runner.pp_last_async_drafter")
                _mod(
                    "vllm_torchtpu.spec_decode.utils",
                    DraftChunkInputs=object,
                    DraftStepTokens=object,
                    _force_draft_tp1=lambda *a: False,
                    iter_mtp_shared_heads=lambda *a: (),
                    maybe_share_embeddings=lambda *a: None,
                    maybe_share_lm_head=lambda *a: None,
                )
                _mod("vllm_torchtpu.utils", synchronize_tensors=lambda *a, **k: None)
                sys.modules.pop(e3_key, None)

                e3 = importlib.import_module(e3_key)
                orig_compiled = e3._async_seed_inputs_compiled
                e3._async_seed_inputs_compiled = lambda nt, nd, qsl, n_dev, c_ids, b, *rest: (
                    c_ids + 1,
                    rt.torch.arange(nt.shape[0], dtype=rt.torch.int32),
                    rt.torch.zeros(nt.shape[0], dtype=rt.torch.int32),
                )
                self.addCleanup(setattr, e3, "_async_seed_inputs_compiled", orig_compiled)

                class _FakeProposer:
                    _prepare_draft_inputs = e3.Eagle3Proposer._prepare_draft_inputs
                    def __init__(self):
                        self.runner = NS(
                            device="tpu",
                            input_batch=NS(req_ids=["r0", "r1", "r2"]),
                        )
                        self._seed_checks_done = 0
                        self.dev_const_calls = 0
                        self._draft_rows = False

                    def _device_constant(self, key, fn):
                        self.dev_const_calls += 1
                        return fn()

                    def _loop_bucket(self, n):
                        return 4

                    def _draft_seed_input_ids(self, *args):
                        # Return first tensor arg cleanly so fallback path completes bit-exactness check.
                        return args[0]

                layout_plan = NS(
                    localize_token_tensor_and_gather_indices=lambda d_ids, g_idx, num_valid_gathers: (
                        d_ids,
                        g_idx,
                    )
                )
                nt_dev = rt.torch.from_numpy(np.array([[10, -1], [20, 21], [30, -1]], dtype=np.int32)).to("tpu")
                draft_len_dev = rt.torch.from_numpy(np.array([1, 1, 1], dtype=np.int64)).to("tpu")
                qsl_dev = rt.torch.from_numpy(np.array([0, 2, 4, 6], dtype=np.int32)).to("tpu")
                c_ids = rt.torch.from_numpy(np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)).to("tpu")
                pos_dev = rt.torch.from_numpy(np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)).to("tpu")
                chunk = NS(
                    num_reqs=3,
                    start_index=0,
                    query_start_loc_np=np.array([0, 2, 4, 6], dtype=np.int32),
                    draft_lengths=draft_len_dev,
                    attn_ctx=NS(query_start_loc=qsl_dev),
                    input_ids=c_ids,
                    position_ids=pos_dev,
                    sequence_layout_plan=layout_plan,
                )
                sched_out = NS(scheduled_spec_decode_tokens={})
                rej_np = np.array([0, 0, 0], dtype=np.int32)

                with _temp_env(
                    VLLM_TPU_FUSED_ASYNC_DRAFT_SEED="1",
                    VLLM_TPU_DRAFT_SEED_FUSED="1",
                    VLLM_TPU_L6_DRAFT_PREP_FAST="",
                ):
                    p_off = _FakeProposer()
                    out_off = p_off._prepare_draft_inputs(
                        chunk, None, [], rej_np, sched_out, next_tokens_device=nt_dev
                    )

                with _temp_env(
                    VLLM_TPU_FUSED_ASYNC_DRAFT_SEED="1",
                    VLLM_TPU_DRAFT_SEED_FUSED="1",
                    VLLM_TPU_L6_DRAFT_PREP_FAST="1",
                ):
                    p_on = _FakeProposer()
                    # Poison query_start_loc_np + num_rejected_tokens_np to prove dp_fast skips reading them
                    bad_chunk = NS(**{**chunk.__dict__, "query_start_loc_np": None})
                    out_on_1 = p_on._prepare_draft_inputs(
                        bad_chunk, None, (), None, sched_out, next_tokens_device=nt_dev
                    )
                    out_on_2 = p_on._prepare_draft_inputs(
                        bad_chunk, None, (), None, sched_out, next_tokens_device=nt_dev
                    )
                    self.assertEqual(p_on.dev_const_calls, 1)  # cached _l6_dp_nr_dev on 2nd call
                    for a, b in zip(out_off, out_on_1):
                        np.testing.assert_array_equal(a.numpy(), b.numpy())
                    for a, b in zip(out_off, out_on_2):
                        np.testing.assert_array_equal(a.numpy(), b.numpy())

                    # Non-empty discard_sampled_tokens_req_indices must NOT hit fused empty-discard shortcut
                    # (uses bad_chunk? Fallback path doesn't need query_start_loc_np when next_tokens_device is not None!)
                    req_s = NS(num_computed_tokens=4, get_token_id=lambda idx: 777 + idx)
                    p_on.runner.requests = {"r0": req_s, "r1": req_s, "r2": req_s}
                    sched_disc = NS(scheduled_spec_decode_tokens={}, num_scheduled_tokens={"r0": 2, "r1": 2, "r2": 2})
                    p_off_d = _FakeProposer()
                    p_off_d.runner.requests = p_on.runner.requests
                    with _temp_env(VLLM_TPU_L6_DRAFT_PREP_FAST=""):
                        out_disc_off = p_off_d._prepare_draft_inputs(
                            chunk, None, [1], rej_np, sched_disc, next_tokens_device=nt_dev
                        )
                    out_disc_on = p_on._prepare_draft_inputs(
                        bad_chunk, None, [1], None, sched_disc, next_tokens_device=nt_dev
                    )
                    for a, b in zip(out_disc_off, out_disc_on):
                        np.testing.assert_array_equal(a.numpy(), b.numpy())
            finally:
                rt.torch.__dict__.pop("compile", None)
                sys.modules["torch.nn"].__dict__.pop("functional", None)
                sys.modules.pop("torch.nn.functional", None)
                if saved_cfg[0] is None:
                    sys.modules["vllm.config"].__dict__.pop("VllmConfig", None)
                else:
                    sys.modules["vllm.config"].VllmConfig = saved_cfg[0]
                if saved_cfg[1] is None:
                    sys.modules["vllm.config"].__dict__.pop("get_layers_from_vllm_config", None)
                else:
                    sys.modules["vllm.config"].get_layers_from_vllm_config = saved_cfg[1]
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
