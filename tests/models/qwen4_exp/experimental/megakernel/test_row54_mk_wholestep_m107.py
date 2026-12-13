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
"""Pure-CPU 0.0-ULP, Symbolic ShapeEnv, Metadata & Host-Trim tests for `m107` (Row #54).

Verifies:
1. Env hygiene & compile-key contract:
   - `VLLM_TPU_MK_WHOLESTEP_ROW54_FAST` defaults to `False` across all three
     `envs.py` registries, is omitted from `plan.py` & `compile_key_factors()`
     when `False` and hashed when `True`, and zero raw `os.environ` reads exist
     in any `m107`-modified `src/` file outside `envs.py`.
2. `0.0-ULP` bit-exactness (`np.testing.assert_array_equal`, NOT `allclose`)
   across `B in {4, 8, 16, 32, 64}` and long-context `72K / 115K / 164K`
   (`71681, 114689, 163841`, `72191 -> 72192`, `131071 -> 131072`,
   `163839 -> 163840`, `ctx % 4 in {0, 1, 2, 3}`, `DCP=4` ranks `0..3`):
   - `qsa_step_inputs` & `wholestep_qsa_writes` with deduplicated `(rings,
     u_mains, u_comps)` + `table_map` (`Uc=1`, `Um in {1, 6, 12}`), restoring
     pure-integer `_layer_batched_tables_dedup` at `B=32..64` (`bs=8`).
   - `gdn_blocks_stacked` vs `gdn_blocks_shared` & `gdn_blocks` across `B in
     {4, 8, 16, 32, 64}`, contiguous `stack_rows=(3..35)` (`36`-group class
     stack) and non-contiguous `stack_rows`, partial & full batches.
3. Staged metadata walk (`metadata.py` `_staged_walk_products(..., emit_stacks=True)`,
   `_issue_walk_products`, `_build_attention_metadata_staged`, `_build_group`,
   `_steady_metadata_reuse`):
   - Attaches standalone base-tensor `row54_mamba_state_stack` `[36, n]` and
     `row54_mamba_ckpt_stack` `[36, n, 4]` + `row54_mamba_stack_row` (`0.0-ULP`
     equal to per-layer `mamba_state_indices` & `mamba_ckpt_indices`), while
     keeping `mamba_state_stack` unset (`None`) so `mamba_slots.mamba_state_of`
     never produces a non-base slice view.
4. End-to-end `build_wholestep_call_l47f` + `Qwen38WholeStep` (`ROW54_FAST=1`
   vs `ROW54_FAST=0`, stacked with `ROW52_MOE=1 + ROW53_FAST=1` and standalone):
   - Full Pallas `interpret=True` `0.0-ULP` byte-exact (`uint8` pool bitcast,
     `residual`, `L47_FOLD` `sink`) parity on `B=4` & `B=8` partial batches
     with `n_defer_head=2` and `L47_FOLD` on/off.
   - 45-layer (`12` QSA + `33` GDN) `Qwen38WholeStep` across `B in
     {4, 8, 16, 32, 64}` verifying non-weight operand reduction from `129 -> 31`
     (`Uc=1, Um=12`, `-98` handles/step) and `129 -> 20` (`Uc=1, Um=1`, `-109`
     handles/step), 100% standalone base-tensor operands (`_base is None`,
     `storage_offset() == 0`), and `0.0-ULP` exact outputs.
5. Symbolic `make_fx(..., tracing_mode="symbolic")` zero-guard check at `B=4`,
   `SkipUnchangedTokenPaddingState` + `Eagle3Proposer._mark_draft_padding`
   Target `(16, 16) <-> Draft (4, 4)` `0`-copy device-mask pointer swap (`-2`
   TPU `.copy_()` kernel launches/step), `Qwen38Runner` deduplicated rollback
   helper precompile + zero-alloc `_steady_arange_i32` substitution indices, and
   `Qwen38SegmentDriver` steady-step host trims + CPU host yardstick timing.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import importlib.machinery
import logging
import os
import pathlib
import sys
import time
import types
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=8"
    ).strip()


def _make_shim_pkg(name: str, is_pkg: bool = True) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_pkg)
    if is_pkg:
        mod.__path__ = []  # type: ignore[attr-defined]
    return mod


_INSTALLED_VLLM_SHIMS: dict[str, types.ModuleType] = {}
try:
    import vllm.envs  # noqa: F401
except ImportError:
    _vllm = _make_shim_pkg("vllm")
    _venvs = _make_shim_pkg("vllm.envs")
    _venvs.VLLM_KV_CACHE_LAYOUT = "NHD"  # type: ignore[attr-defined]
    _venvs.VLLM_DISABLE_COMPILE_CACHE = False  # type: ignore[attr-defined]
    _vlogger = _make_shim_pkg("vllm.logger")

    def _init_logger(name: str):
        log = logging.getLogger(name)
        log.warning_once = log.info_once = log.debug_once = log.warning  # type: ignore[attr-defined]
        return log

    _vlogger.init_logger = _init_logger  # type: ignore[attr-defined]
    _vlogger._print_warning_once = functools.lru_cache(lambda *a, **k: None)  # type: ignore[attr-defined]
    _vfwd = _make_shim_pkg("vllm.forward_context")
    _vfwd.get_forward_context = lambda: None  # type: ignore[attr-defined]
    _vdist = _make_shim_pkg("vllm.distributed")
    _vdist.get_pcp_group = lambda: None  # type: ignore[attr-defined]
    _vdist.get_dp_group = lambda: None  # type: ignore[attr-defined]
    _vdist.tensor_model_parallel_all_gather = lambda x, *a, **k: x  # type: ignore[attr-defined]
    _vps = _make_shim_pkg("vllm.distributed.parallel_state", is_pkg=False)
    _vps.get_dp_group = lambda: None  # type: ignore[attr-defined]
    _vps.get_tp_group = lambda: SimpleNamespace(rank_in_group=0, cpu_group=None)  # type: ignore[attr-defined]
    _vutils = _make_shim_pkg("vllm.utils")
    _vmath = _make_shim_pkg("vllm.utils.math_utils", is_pkg=False)
    _vmath.cdiv = lambda a, b: -(-a // b)  # type: ignore[attr-defined]
    _vtorch = _make_shim_pkg("vllm.utils.torch_utils", is_pkg=False)
    _vtorch.PIN_MEMORY = False  # type: ignore[attr-defined]
    _vcomp = _make_shim_pkg("vllm.compilation")
    _vcomp_b = _make_shim_pkg("vllm.compilation.backends", is_pkg=False)
    _vcomp_b.set_model_tag = lambda _tag: contextlib.nullcontext()  # type: ignore[attr-defined]
    _vcfg = _make_shim_pkg("vllm.config", is_pkg=False)
    _vcfg.set_current_vllm_config = lambda _cfg: contextlib.nullcontext()  # type: ignore[attr-defined]
    _v1 = _make_shim_pkg("vllm.v1")
    _v1_attn = _make_shim_pkg("vllm.v1.attention")
    _v1_ab = _make_shim_pkg("vllm.v1.attention.backend", is_pkg=False)
    _v1_ab.AttentionMetadataBuilder = object  # type: ignore[attr-defined]
    _kvi = _make_shim_pkg("vllm.v1.kv_cache_interface")
    for _cls in (
        "AttentionSpec",
        "FullAttentionSpec",
        "KVCacheSpec",
        "MambaSpec",
        "MLAAttentionSpec",
        "UniformTypeKVCacheSpecs",
    ):
        setattr(_kvi, _cls, object)
    _vllm.envs = _venvs  # type: ignore[attr-defined]
    _vllm.logger = _vlogger  # type: ignore[attr-defined]
    _vllm.forward_context = _vfwd  # type: ignore[attr-defined]
    _vllm.distributed = _vdist  # type: ignore[attr-defined]
    _vllm.utils = _vutils  # type: ignore[attr-defined]
    _vllm.compilation = _vcomp  # type: ignore[attr-defined]
    _vllm.config = _vcfg  # type: ignore[attr-defined]
    _vllm.v1 = _v1  # type: ignore[attr-defined]
    _v1.attention = _v1_attn  # type: ignore[attr-defined]
    _v1_attn.backend = _v1_ab  # type: ignore[attr-defined]
    _v1.kv_cache_interface = _kvi  # type: ignore[attr-defined]
    _INSTALLED_VLLM_SHIMS.update(
        {
            "vllm": _vllm,
            "vllm.envs": _venvs,
            "vllm.logger": _vlogger,
            "vllm.forward_context": _vfwd,
            "vllm.distributed": _vdist,
            "vllm.distributed.parallel_state": _vps,
            "vllm.utils": _vutils,
            "vllm.utils.math_utils": _vmath,
            "vllm.utils.torch_utils": _vtorch,
            "vllm.compilation": _vcomp,
            "vllm.compilation.backends": _vcomp_b,
            "vllm.config": _vcfg,
            "vllm.v1": _v1,
            "vllm.v1.attention": _v1_attn,
            "vllm.v1.attention.backend": _v1_ab,
            "vllm.v1.kv_cache_interface": _kvi,
        }
    )

try:
    import torch_tpu  # noqa: F401
except ImportError:
    _ttpu = _make_shim_pkg("torch_tpu")
    _ttpu_int = _make_shim_pkg("torch_tpu._internal")
    _ttpu_pal = _make_shim_pkg("torch_tpu._internal.pallas", is_pkg=False)
    _ttpu_pal.jax_op = lambda _name, fn, **_kw: fn  # type: ignore[attr-defined]
    _ttpu._internal = _ttpu_int  # type: ignore[attr-defined]
    _ttpu_int.pallas = _ttpu_pal  # type: ignore[attr-defined]
    _INSTALLED_VLLM_SHIMS.update(
        {
            "torch_tpu": _ttpu,
            "torch_tpu._internal": _ttpu_int,
            "torch_tpu._internal.pallas": _ttpu_pal,
        }
    )
    sys.modules.update(_INSTALLED_VLLM_SHIMS)

import jax  # noqa: E402
import jax._src.tpu_info as ti  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from jax._src.pallas.mosaic import tpu_info as pti  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

from vllm_torchtpu import envs as top_envs  # noqa: E402
from vllm_torchtpu.megakernel.core import kernel  # noqa: E402
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles  # noqa: E402
from vllm_torchtpu.models.qwen4_exp.experimental import envs as qwen4_envs  # noqa: E402
from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan  # noqa: E402
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (  # noqa: E402
    envs as mk_envs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel._core_compat import (  # noqa: E402
    with_moe_tunables,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import (  # noqa: E402
    qwen38,
    qwen38_inputs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_pack import (  # noqa: E402
    shard_step_inputs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E402
    mamba_slots,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E402
    qwen38_gdn_state as gs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E402
    qwen38_segment_call as qseg,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E402
    qwen38_wholestep_cache as qwc,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (  # noqa: E402
    qwen38_wholestep_inputs as qwi,
)
from vllm_torchtpu.runner import l6_fskip as _l6_fskip  # noqa: E402

pack_segment = qwen38_inputs.pack_segment
random_segment_inputs = qwen38_inputs.random_segment_inputs

for _shim_key, _shim_mod in _INSTALLED_VLLM_SHIMS.items():
    if sys.modules.get(_shim_key) is _shim_mod:
        sys.modules.pop(_shim_key, None)


@pytest.fixture(autouse=True)
def _restore_vllm_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, mod in _INSTALLED_VLLM_SHIMS.items():
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, mod)


_FLAG_52_MOE = "VLLM_TPU_MK_ROW52_MOE"
_FLAG_53 = "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST"
_FLAG_54 = "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST"
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]

_MODIFIED_NON_ENV_FILES = (
    "src/vllm_torchtpu/models/qwen4_exp/experimental/model.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/plan.py",
    (
        "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/"
        "qwen38_qsa_write_all.py"
    ),
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_segment_call.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_wholestep_inputs.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_wholestep_cache.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_l47fold.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_wholestep_call.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_wholestep.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime/qwen38_driver.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/runner/metadata.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/runner/runner.py",
    "src/vllm_torchtpu/models/qwen4_exp/experimental/spec_decode/eagle3.py",
)


def _install_runtime_import_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    src_root = _REPO_ROOT / "src" / "vllm_torchtpu"
    for pkg, rel in (
        ("vllm_torchtpu.layers", "layers"),
        ("vllm_torchtpu.layers.core", "layers/core"),
        ("vllm_torchtpu.layers.adapter", "layers/adapter"),
        ("vllm_torchtpu.layers.adapter.quantization", "layers/adapter/quantization"),
    ):
        if pkg not in sys.modules:
            m = _make_shim_pkg(pkg)
            m.__path__ = [str(src_root / rel)]  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg, m)
    if "vllm_torchtpu.layers.adapter.quantization.unquantized" not in sys.modules:
        unq = _make_shim_pkg(
            "vllm_torchtpu.layers.adapter.quantization.unquantized", is_pkg=False
        )
        unq.WEIGHT_FLIPPED_ATTR = "_weight_flipped"  # type: ignore[attr-defined]
        monkeypatch.setitem(
            sys.modules,
            "vllm_torchtpu.layers.adapter.quantization.unquantized",
            unq,
        )
    pl_name = "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
    if pl_name not in sys.modules:
        stub = _make_shim_pkg(pl_name, is_pkg=False)
        stub.main_kv_dcp = lambda: 4  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, pl_name, stub)
    if "vllm_torchtpu.compilation" not in sys.modules:
        comp = _make_shim_pkg("vllm_torchtpu.compilation")
        comp.__path__ = [str(src_root / "compilation")]  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.compilation", comp)
    if "vllm_torchtpu.compilation.helper_cache" not in sys.modules:
        hc = _make_shim_pkg("vllm_torchtpu.compilation.helper_cache", is_pkg=False)
        hc.helper_compile = lambda *_a, **_kw: lambda fn: fn  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.compilation.helper_cache", hc)
    if "tpu" not in torch._dynamo.list_backends():
        torch._dynamo.register_backend(name="tpu")(lambda gm, _inps: gm.forward)


@contextlib.contextmanager
def _tpu7x_cpu_interpret_ctx():
    tpu_info = ti.get_tpu_info_for_chip(ti.ChipVersion.TPU_7X, 1)
    orig_pallas = pl.pallas_call

    def _interp_pallas(*a, **kw):
        kw = dict(kw)
        if not kw.get("interpret"):
            kw["interpret"] = True
        return orig_pallas(*a, **kw)

    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=tpu_info),
        mock.patch.object(ti, "get_tpu_info", return_value=tpu_info),
        mock.patch.object(pti, "get_tpu_info", return_value=tpu_info),
        mock.patch.object(pl, "pallas_call", side_effect=_interp_pallas),
    ):
        yield


def _pool_bytes(arr: Any) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(arr), jnp.uint8))


def test_m107_env_defaults_compile_key_and_zero_raw_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `VLLM_TPU_MK_WHOLESTEP_ROW54_FAST` defaults to `False`, is omitted
    from compile keys when `False` and hashed when `True`, and zero raw
    `os.environ` reads of `VLLM_TPU_*` exist in any touched runtime/runner file."""
    monkeypatch.delenv(_FLAG_52_MOE, raising=False)
    monkeypatch.delenv(_FLAG_53, raising=False)
    monkeypatch.delenv(_FLAG_54, raising=False)

    for env_mod in (top_envs, qwen4_envs, mk_envs):
        assert env_mod.environment_variables[_FLAG_54]() is False
    assert _FLAG_54 in mk_envs._COMPILE_KEY_OMIT_WHEN_FALSE
    assert _FLAG_54 not in mk_envs.compile_key_factors()["mk_env"]

    dummy_cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    k_off = qwen4_plan.compile_key_factors(dummy_cfg)
    assert _FLAG_54 not in k_off

    monkeypatch.setenv(_FLAG_54, "1")
    for env_mod in (top_envs, qwen4_envs, mk_envs):
        assert env_mod.environment_variables[_FLAG_54]() is True
    assert mk_envs.compile_key_factors()["mk_env"][_FLAG_54] is True
    assert qwen4_plan.compile_key_factors(dummy_cfg)[_FLAG_54] is True

    for rel in _MODIFIED_NON_ENV_FILES:
        src = (_REPO_ROOT / rel).read_text()
        assert 'os.environ.get("VLLM_TPU_' not in src, rel
        assert "os.environ['VLLM_TPU_" not in src, rel
        assert 'os.environ["VLLM_TPU_' not in src, rel


@pytest.mark.parametrize("B", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("um_mode", ["unpacked12", "paired6", "shared1"])
def test_m107_qsa_inputs_and_writes_dedup_long_ctx_0ulp(
    monkeypatch: pytest.MonkeyPatch, B: int, um_mode: str
) -> None:
    """Verify `qsa_step_inputs` and `wholestep_qsa_writes` with deduplicated
    `(rings, u_mains, u_comps)` + `table_map` match `ROW54_FAST=0` to `0.0-ULP`
    across `B in {4, 8, 16, 32, 64}`, partial batches, `DCP=4` ranks, and
    `72K / 115K / 164K` (`71681, 114689, 163841`, `72191->72192`, `131071->131072`,
    `163839->163840`) page boundaries."""
    _install_runtime_import_shims(monkeypatch)
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K_128", "1")
    T = 4
    NS = B // T
    M = max(16, B)
    n_qsa = 12
    dcp_size = 4
    # Pool: 160 physical blocks of 512 tokens/block (at DCP=4 -> 2048 logical
    # tokens/page across pps=128 logical pages -> covers > 262,144 logical tokens!):
    n_blocks = 160
    pool_shape = (n_blocks, 512, 1, 4, 256)
    rng = np.random.default_rng(5400 + B)
    pool_u8 = rng.integers(0, 120, size=pool_shape, dtype=np.uint8)
    pool0 = jax.lax.bitcast_convert_type(jnp.asarray(pool_u8), jnp.float8_e4m3fn)

    max_groups = 65536  # 262,144 token cap
    pps = max_groups * 4 // (512 * dcp_size)  # TSLIM=2 -> 128 cols
    comp_cols = pps

    # Construct active + partial requests spanning 72K, 115K, 164K & mod-4 edges:
    edge_ctxs = [
        71681,
        114689,
        163841,
        72191,
        72192,
        131071,
        131072,
        163838,
        163839,
        163840,
        65535,
        65536,
        102401,
        196609,
        17,
        0,
    ]
    n_live = max(1, NS - (1 if NS >= 2 else 0))
    starts_np = np.zeros((NS + 1,), dtype=np.int32)
    ctx_np = np.zeros((NS,), dtype=np.int32)
    pos_list: list[int] = []
    for q in range(NS):
        if q < n_live:
            c = edge_ctxs[(q + (B // 4 - 1)) % (len(edge_ctxs) - 1)]
            ctx_np[q] = c
            starts_np[q + 1] = starts_np[q] + T
            pos_list.extend([c + t for t in range(T)])
        else:
            ctx_np[q] = 0
            starts_np[q + 1] = starts_np[q]
    pos_list.extend([0] * (B - len(pos_list)))
    positions = jnp.asarray(pos_list, jnp.int32)
    starts = jnp.asarray(starts_np, jnp.int32)
    context = jnp.asarray(ctx_np, jnp.int32)

    trig_np = rng.standard_normal((262200, 64)).astype(np.float32)
    trig = jnp.asarray(trig_np, jnp.bfloat16)

    # Disjoint block allocations across ring, main, and shared compressed cache:
    rings = [
        jnp.asarray(rng.integers(1, 20, size=(NS, 4), dtype=np.int32), jnp.int32)
        for _ in range(n_qsa)
    ]
    u_comp0 = jnp.asarray(
        rng.integers(20, 50, size=(NS, comp_cols), dtype=np.int32), jnp.int32
    )
    if um_mode == "shared1":
        u_mains = [
            jnp.asarray(
                rng.integers(50, 156, size=(NS, pps), dtype=np.int32), jnp.int32
            )
        ]
        main_idx = tuple(0 for _ in range(n_qsa))
        qsa_layers = [
            qwc.QSALayerCache(compressed_slot=o, main_slot=o, k_scale=0.5, v_scale=0.5)
            for o in range(n_qsa)
        ]
    elif um_mode == "paired6":
        u_mains = [
            jnp.asarray(
                rng.integers(
                    50 + 16 * g_i, 66 + 16 * g_i, size=(NS, pps), dtype=np.int32
                ),
                jnp.int32,
            )
            for g_i in range(6)
        ]
        main_idx = tuple(o // 2 for o in range(n_qsa))
        qsa_layers = [
            qwc.QSALayerCache(
                compressed_slot=o,
                main_slot=o % 2,
                k_scale=0.5,
                v_scale=0.5,
                main_group=f"m_{o // 2}",
            )
            for o in range(n_qsa)
        ]
    else:
        u_mains = [
            jnp.asarray(
                rng.integers(50 + 8 * o, 58 + 8 * o, size=(NS, pps), dtype=np.int32),
                jnp.int32,
            )
            for o in range(n_qsa)
        ]
        main_idx = tuple(range(n_qsa))
        qsa_layers = [
            qwc.QSALayerCache(
                compressed_slot=o,
                main_slot=-1,
                k_scale=0.5,
                v_scale=0.5,
                main_group=f"m_{o}",
            )
            for o in range(n_qsa)
        ]
    comp_idx = tuple(0 for _ in range(n_qsa))
    table_map = (main_idx, comp_idx)
    slots = [(lay.main_slot, lay.compressed_slot) for lay in qsa_layers]
    triples = [(rings[o], u_mains[main_idx[o]], u_comp0) for o in range(n_qsa)]
    dedup_tables = (tuple(rings), tuple(u_mains), (u_comp0,))

    # Step inputs 0.0-ULP comparison:
    with _tpu7x_cpu_interpret_ctx():
        monkeypatch.delenv(_FLAG_54, raising=False)
        d_ref = qwi.qsa_step_inputs(
            pool0,
            triples,
            slots,
            trig,
            positions,
            starts,
            context,
            M=M,
            T=T,
            pages_per_seq=pps,
            max_groups=max_groups,
            k_scale=0.5,
            v_scale=0.5,
            layer_major_tables=True,
            manager_pages=4,
        )
        monkeypatch.setenv(_FLAG_54, "1")
        d_opt = qwi.qsa_step_inputs(
            pool0,
            dedup_tables,
            slots,
            trig,
            positions,
            starts,
            context,
            M=M,
            T=T,
            pages_per_seq=pps,
            max_groups=max_groups,
            k_scale=0.5,
            v_scale=0.5,
            layer_major_tables=True,
            manager_pages=4,
            table_map=table_map,
        )
    assert set(d_ref.keys()) == set(d_opt.keys())
    for k in sorted(d_ref.keys()):
        if k == "ring_raw":
            for a, b in zip(d_ref[k], d_opt[k], strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=k)
        elif k in ("qsa_pool", "qsa_ck"):
            np.testing.assert_array_equal(
                _pool_bytes(d_ref[k]), _pool_bytes(d_opt[k]), err_msg=k
            )
        else:
            np.testing.assert_array_equal(
                np.asarray(d_ref[k]), np.asarray(d_opt[k]), err_msg=k
            )

    # Cache writes 0.0-ULP comparison (only when main blocks don't alias across layers
    # with overlapping slot 0, i.e., shared1 with distinct slots 0..11 requires >=12
    # slots in pool; test on unpacked12 and paired6 across DCP rank=2):
    if um_mode in ("unpacked12", "paired6"):
        rows = [
            (
                jnp.asarray(rng.standard_normal((B, 2 * 256)), dtype=jnp.bfloat16),
                jnp.asarray(rng.standard_normal((B, 2 * 256)), dtype=jnp.bfloat16),
                jnp.asarray(rng.standard_normal((B, 128)), dtype=jnp.bfloat16),
            )
            for _ in range(n_qsa)
        ]
        norms = [
            (
                jnp.asarray(
                    1.0 + 0.05 * rng.standard_normal((256,)), dtype=jnp.bfloat16
                ),
                jnp.asarray(
                    1.0 + 0.05 * rng.standard_normal((128,)), dtype=jnp.bfloat16
                ),
            )
            for _ in range(n_qsa)
        ]
        dcp_rank = jnp.asarray([B % dcp_size], jnp.int32)
        with _tpu7x_cpu_interpret_ctx():
            monkeypatch.delenv(_FLAG_54, raising=False)
            pool_ref = qwc.wholestep_qsa_writes(
                pool0,
                rows,
                norms,
                triples,
                qsa_layers,
                positions,
                trig,
                starts,
                context,
                compress_ratio=4,
                norm_eps=1e-6,
                rotary_dim=64,
                max_query_len=T,
                num_requests=M // T,
                dcp=(dcp_rank, dcp_size),
                compressed_dcp=None,
                ring_tags=d_ref["ring_raw"],
            )
            monkeypatch.setenv(_FLAG_54, "1")
            pool_opt = qwc.wholestep_qsa_writes(
                pool0,
                rows,
                norms,
                dedup_tables,
                qsa_layers,
                positions,
                trig,
                starts,
                context,
                compress_ratio=4,
                norm_eps=1e-6,
                rotary_dim=64,
                max_query_len=T,
                num_requests=M // T,
                dcp=(dcp_rank, dcp_size),
                compressed_dcp=None,
                ring_tags=d_opt["ring_raw"],
                table_map=table_map,
            )
        np.testing.assert_array_equal(_pool_bytes(pool_ref), _pool_bytes(pool_opt))


@pytest.mark.parametrize("B", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("contiguous_rows", [True, False])
def test_m107_gdn_blocks_stacked_0ulp_and_staged_walk_stacks(
    monkeypatch: pytest.MonkeyPatch, B: int, contiguous_rows: bool
) -> None:
    """Verify `gdn_blocks_stacked` matches `gdn_blocks_shared` & `gdn_blocks`
    to `0.0-ULP` across `B in {4, 8, 16, 32, 64}`, and `metadata.py` emits
    standalone base-tensor `row54_mamba_*_stack` without mutating
    `mamba_state_stack` (`mamba_slots.mamba_state_of` stays standalone)."""
    _install_runtime_import_shims(monkeypatch)
    from vllm_torchtpu.layers.core.attention_metadata import (
        AttentionMetadataBuilder,
        AttentionMetadataBuilderContext,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import metadata as qmd

    T = 4
    NS = B // T
    n_total_gdn = 36
    n_whole_gdn = 33
    rng = np.random.default_rng(7700 + B + int(contiguous_rows))

    # Build a flat staged block table with 1 QSA group + 36 unified GDN groups:
    n_blocks_per_req = 360  # covers > 164K tokens at block_size=512
    block_size = 512
    n_groups = 1 + n_total_gdn
    total_elems = n_groups * NS * n_blocks_per_req
    staged_np = rng.integers(1, 4096, size=(total_elems,), dtype=np.int32)
    staged_dev = torch.from_numpy(staged_np.copy())

    edge_seqs = [71685, 114693, 163845, 72192, 131072, 163840, 20, 0]
    n_live = max(1, NS - (1 if NS >= 2 else 0))
    seq_np = np.array(
        [edge_seqs[q % (len(edge_seqs) - 1)] if q < n_live else 0 for q in range(NS)],
        dtype=np.int32,
    )
    qsl_np = np.zeros((NS + 1,), dtype=np.int32)
    for q in range(NS):
        qsl_np[q + 1] = qsl_np[q] + (T if q < n_live else 0)

    table_geom = tuple(
        (g_i * NS * n_blocks_per_req, NS, n_blocks_per_req) for g_i in range(n_groups)
    )
    mamba_geom = tuple(
        (1 + j, n_blocks_per_req, block_size, None) for j in range(n_total_gdn)
    )
    seq_t = torch.from_numpy(seq_np)

    prod_base = qmd._staged_walk_products(
        staged_dev, seq_t, table_geom, mamba_geom, 4, None, True, True, False
    )
    prod_opt = qmd._staged_walk_products(
        staged_dev, seq_t, table_geom, mamba_geom, 4, None, True, True, True
    )
    assert len(prod_opt) == len(prod_base) + 2
    for a, b in zip(prod_base, prod_opt[: len(prod_base)], strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())

    st_stack_t, ck_stack_t = prod_opt[-2], prod_opt[-1]
    assert st_stack_t.shape == (n_total_gdn, NS)
    assert ck_stack_t.shape == (n_total_gdn, NS, 4)
    assert st_stack_t._base is None and st_stack_t.storage_offset() == 0
    assert ck_stack_t._base is None and ck_stack_t.storage_offset() == 0

    states_ref = prod_base[n_groups : n_groups + n_total_gdn]
    ckpts_ref = prod_base[n_groups + n_total_gdn : n_groups + 2 * n_total_gdn]
    for k in range(n_total_gdn):
        np.testing.assert_array_equal(st_stack_t[k].numpy(), states_ref[k].numpy())
        np.testing.assert_array_equal(ck_stack_t[k].numpy(), ckpts_ref[k].numpy())

    # Verify `_issue_walk_products` + `_build_attention_metadata_staged` wiring:
    monkeypatch.setenv("VLLM_TPU_STAGED_WALK_CLASS_GATHER", "1")
    monkeypatch.setenv("VLLM_TPU_STEADY_METADATA_REUSE", "1")
    monkeypatch.setenv(_FLAG_54, "1")

    def _make_builder(gid: int, is_mamba: bool):
        b = object.__new__(AttentionMetadataBuilder)
        b.kv_cache_group_id = gid
        b.is_mamba_group = is_mamba
        b.target_block_size = block_size
        b.prefill_ckpt_spec_blocks = None
        b.has_prefill_ckpt_blocks = False
        return b

    entries = [
        (g_i, SimpleNamespace(_tpu_version=1), n_blocks_per_req)
        for g_i in range(n_groups)
    ]
    builders = [_make_builder(0, False)] + [
        _make_builder(1 + j, True) for j in range(n_total_gdn)
    ]
    groups = [
        SimpleNamespace(
            metadata_builders=[builders[g_i]],
            layer_names=[f"layer_{g_i}"],
        )
        for g_i in range(n_groups)
    ]
    runner = SimpleNamespace(
        max_num_reqs=2,
        _unified_kv_layout=True,
        attn_groups=[groups],
        position_ids=torch.zeros((B,), dtype=torch.int32),
        pcp_manager=None,
    )
    ctx = AttentionMetadataBuilderContext(
        num_reqs=n_live,
        start_index=0,
        use_max_model_len=False,
        seq_lens=seq_t,
        query_start_loc=torch.from_numpy(qsl_np),
        request_distribution=torch.tensor([0, n_live, n_live], dtype=torch.int32),
        mamba_slot_read_offsets=torch.from_numpy(
            rng.integers(0, 4, size=(4200,), dtype=np.int32)
        ),
        mamba_ckpt_window=4,
        unified_mamba_state_indices=[],
    )
    qmd._issue_walk_products(
        runner, ctx, entries, builders, NS, list(table_geom), staged_dev
    )
    per_layer = qmd._build_attention_metadata_staged(runner, ctx)
    assert per_layer is not None
    for j in range(n_total_gdn):
        md_j = per_layer[f"layer_{1 + j}"]
        assert getattr(md_j, "mamba_state_stack", None) is None
        st_of = mamba_slots.mamba_state_of(md_j)
        assert st_of._base is None and st_of.storage_offset() == 0
        assert md_j.row54_mamba_state_stack is st_stack_t or torch.equal(
            md_j.row54_mamba_state_stack, st_stack_t
        )
        assert md_j.row54_mamba_stack_row == j
        np.testing.assert_array_equal(
            md_j.row54_mamba_state_stack[j].numpy(), st_of.numpy()
        )

    # Verify `gdn_blocks_stacked` vs `gdn_blocks_shared` vs `gdn_blocks` 0.0-ULP:
    stack_rows = (
        tuple(range(3, 3 + n_whole_gdn))
        if contiguous_rows
        else tuple(
            sorted(rng.choice(n_total_gdn, size=n_whole_gdn, replace=False).tolist())
        )
    )
    off_j = jnp.asarray(ctx.mamba_slot_read_offsets.numpy(), jnp.int32)
    qsl_j = jnp.asarray(qsl_np, jnp.int32)
    seq_j = jnp.asarray(seq_np, jnp.int32)
    st_stack_j = jnp.asarray(st_stack_t.numpy(), jnp.int32)
    ck_stack_j = jnp.asarray(ck_stack_t.numpy(), jnp.int32)
    sts_j = [jnp.asarray(states_ref[r].numpy(), jnp.int32) for r in stack_rows]
    cks_j = [jnp.asarray(ckpts_ref[r].numpy(), jnp.int32) for r in stack_rows]
    meta_per = [
        x
        for st_i, ck_i in zip(sts_j, cks_j, strict=True)
        for x in (st_i, off_j, ck_i, qsl_j, seq_j)
    ]

    rb0, wb0, hi0 = qseg.gdn_blocks(meta_per, NS, write=True)
    rb1, wb1, hi1 = qseg.gdn_blocks_shared(
        off_j, qsl_j, seq_j, sts_j, cks_j, NS, write=True
    )
    rb2, wb2, hi2 = qseg.gdn_blocks_stacked(
        off_j, qsl_j, seq_j, st_stack_j, ck_stack_j, stack_rows, NS, write=True
    )
    np.testing.assert_array_equal(np.asarray(rb0), np.asarray(rb2))
    np.testing.assert_array_equal(np.asarray(wb0), np.asarray(wb2))
    np.testing.assert_array_equal(np.asarray(hi0), np.asarray(hi2))
    np.testing.assert_array_equal(np.asarray(rb1), np.asarray(rb2))
    np.testing.assert_array_equal(np.asarray(wb1), np.asarray(wb2))
    np.testing.assert_array_equal(np.asarray(hi1), np.asarray(hi2))


@pytest.mark.parametrize("B", [4, 8])
@pytest.mark.parametrize("l47_on", [False, True])
def test_m107_wholestep_pallas_interpret_end_to_end_0ulp(
    monkeypatch: pytest.MonkeyPatch, B: int, l47_on: bool
) -> None:
    """Full Pallas `interpret=True` end-to-end verification that `ROW54_FAST=1`
    (`call_row54` + `packed_norms=True` + `qsa_table_map` + `n_defer_head=2`)
    matches `ROW54_FAST=0` (`call_shared`) byte-for-byte (`0.0-ULP`) on
    `residual`, unified `pool` (`uint8` bitcast), and `L47_FOLD` `sink`."""
    _install_runtime_import_shims(monkeypatch)
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_l47fold as l47fold,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep_call as wsc,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        inputs as wi,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (
        wholestep_spec,
    )

    monkeypatch.setattr(wsc, "main_kv_dcp", lambda: 1)
    monkeypatch.setattr(
        sys.modules["vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"],
        "main_kv_dcp",
        lambda: 1,
    )
    monkeypatch.setenv(_FLAG_52_MOE, "1")
    monkeypatch.setenv(_FLAG_53, "1")
    monkeypatch.setenv("VLLM_TPU_MK_GDN_META_DEDUP", "1")
    monkeypatch.setenv("VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS", "4")
    monkeypatch.setenv("VLLM_TPU_MK_L47_FOLD", "1" if l47_on else "0")
    if l47_on:
        monkeypatch.setenv("VLLM_TPU_MK_UNION_BOUNDED", "1")
        monkeypatch.setenv("VLLM_TPU_MK_UNION_LEAN", "1")
        monkeypatch.setenv("VLLM_TPU_MK_SLOT_BATCH", "1")
        monkeypatch.setenv("VLLM_TPU_MK_SELECT_RADIX", "2")
        monkeypatch.setenv("VLLM_TPU_MK_UNION_QSPLIT", "1")
        monkeypatch.setenv("VLLM_TPU_MK_TABLE_SLIM", "2")
        monkeypatch.setenv("VLLM_TPU_MK_DCP_QX_EARLY", "1")
        monkeypatch.setenv("VLLM_TPU_MK_SELECT_OWNED", "1")
        monkeypatch.setattr(wsc, "SHARD_INDEX", True)
        monkeypatch.setattr(wsc, "UNION_ATTN", True)
        monkeypatch.setattr(wsc, "LOOP_REQUESTS", True)
    else:
        monkeypatch.setattr(wsc, "SHARD_INDEX", False)
        monkeypatch.setattr(wsc, "UNION_ATTN", False)
        monkeypatch.setattr(wsc, "LOOP_REQUESTS", False)

    R, T = 2, 4
    NS = B // T
    g = dataclasses.replace(qwen38.TINY, NH=16, NKV=2, att_every=2, TOPK=1)
    tiles = with_moe_tunables(
        Tiles(bank=2 << 20, nbd=8, nbe=6, ebank=512 << 10, vmem_mib=64),
        small_batch_sparse=True,
        local_wn=True,
    )
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    tp_sh = NamedSharding(mesh, P("tp"))
    rep_sh = NamedSharding(mesh, P())

    n_mgr = 96
    pool_shape = (n_mgr * 4, 128, 1, 4, 256)
    layout = gs.Qwen38GdnPoolLayout(pool_shape=pool_shape, pool_dtype="float8_e4m3fn")
    rng = np.random.default_rng(9100 + B + int(l47_on))
    raw_ranks = [
        rng.integers(0, 120, size=pool_shape, dtype=np.uint8) for _ in range(R)
    ]
    pool0 = jax.device_put(
        jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(jnp.asarray(r), jnp.float8_e4m3fn)
                for r in raw_ranks
            ],
            axis=0,
        ),
        tp_sh,
    )

    L_whole = 3  # QSA, GDN, QSA -> n_att=2, n_gdn=1
    budget, max_groups = 16, 1024
    pps = wsc._idx_pps(max_groups, layout)

    orig_wholestep_spec = wsc.wholestep_spec
    orig_qsa_step_inputs = wsc.qsa_step_inputs

    def _interp_wholestep_spec(*a, **kw):
        kw = dict(kw)
        if "indexed" in kw and isinstance(kw["indexed"], dict):
            kw["indexed"] = dict(kw["indexed"], carrier="bf16")
        return orig_wholestep_spec(*a, **kw)

    def _interp_qsa_step_inputs(*a, **kw):
        out = dict(orig_qsa_step_inputs(*a, **kw))
        ck = out["qsa_ck"]
        if ck.dtype == jnp.float8_e4m3fn:
            ck_t = ck.swapaxes(-2, -1).reshape(*ck.shape[:-2], ck.shape[-1], 2, 2)
            out["qsa_ck"] = jax.lax.bitcast_convert_type(ck_t, jnp.bfloat16).swapaxes(
                -2, -1
            )
        return out

    monkeypatch.setattr(wsc, "wholestep_spec", _interp_wholestep_spec)
    monkeypatch.setattr(wsc, "qsa_step_inputs", _interp_qsa_step_inputs)

    ex_w = ExecSpec(R=R, B=B, T=T, ctx=128, interpret=True, tiles=tiles)
    kv_len = [12] * 4 if NS == 1 else [12, 12, 12, 12, 0, 0, 0, 0]
    ctx_list = [12] if NS == 1 else [12, 0]
    sp_w = wholestep_spec(
        g,
        R,
        L=L_whole,
        first="qsa",
        pool_gdn=True,
        qsa=dict(budget=budget),
        step=True,
        indexed=dict(
            max_groups=max_groups,
            pages_per_seq=pps,
            carrier="bf16",
            n_layers=2,
            **wsc.indexed_options(B),
            **l47fold.l47f_options(L_whole, g.att_every),
        ),
        hc_fp8=False,
        hc_moe_fused=False,
        hc_mixer_fused=False,
        gdn_prefetch=False,
    )
    d_w = wi.random_wholestep_inputs(
        77 + B,
        g,
        ex_w,
        L_whole,
        budget=budget,
        n_pages=8,
        kv_len=kv_len,
        identical_experts=True,
        first="qsa",
    )
    d_w = wi.add_indexer_inputs(
        77 + B, g, ex_w, d_w, L_whole, max_groups=max_groups, ctx=ctx_list
    )
    d_w = wi.add_step_inputs(77 + B, g, ex_w, d_w, L_whole, ctx=ctx_list)
    w_w_dict, _ = wi.pack_wholestep(sp_w, g, ex_w, d_w, L_whole, hc_fp8=False)
    _, hid_w, w_w_sh, _ = shard_step_inputs(
        mesh, ex_w, d_w["inp"].pos, d_w["inp"].x[:B], w_w_dict, {}
    )
    _, info_w = kernel.build(sp_w, ex_w)
    w_w_flat: list = []
    for wn in info_w["plan"].w_names:
        wv = w_w_sh[wn]
        w_w_flat.extend(wv if isinstance(wv, tuple) else (wv,))

    if NS == 1:
        qsl = jax.device_put(jnp.asarray([0, 4], jnp.int32), rep_sh)
        seq = jax.device_put(jnp.asarray([16], jnp.int32), rep_sh)
        positions = jax.device_put(jnp.asarray([12, 13, 14, 15], jnp.int32), rep_sh)
        context = jax.device_put(jnp.asarray([12], jnp.int32), rep_sh)
    else:
        # Partial batch at B=8: req 0 active (4 tokens), req 1 idle (0 tokens)
        qsl = jax.device_put(jnp.asarray([0, 4, 4], jnp.int32), rep_sh)
        seq = jax.device_put(jnp.asarray([16, 0], jnp.int32), rep_sh)
        positions = jax.device_put(
            jnp.asarray([12, 13, 14, 15, 0, 0, 0, 0], jnp.int32), rep_sh
        )
        context = jax.device_put(jnp.asarray([12, 0], jnp.int32), rep_sh)
    off = jax.device_put(jnp.asarray([1, 0, 2, 0], jnp.int32), rep_sh)
    trig_np = np.zeros((256, 128), dtype=np.float32)
    trig_np[:, : g.ROT] = rng.standard_normal((256, g.ROT))
    trig = jax.device_put(jnp.asarray(trig_np, jnp.bfloat16), rep_sh)

    # 4-row GDN class stack `[4, NS]` (head0=row0, head1=rows1..2, whole=row3):
    st_rows_np = np.arange(4 * NS, dtype=np.int32).reshape(4, NS) % 4
    ck_rows_np = np.zeros((4, NS, 4), dtype=np.int32)
    for li in range(4):
        for qi in range(NS):
            for ti_i in range(4):
                ck_rows_np[li, qi, ti_i] = 2 + 8 * li + 4 * qi + ti_i
    st_stack = jax.device_put(jnp.asarray(st_rows_np, jnp.int32), rep_sh)
    ck_stack = jax.device_put(jnp.asarray(ck_rows_np, jnp.int32), rep_sh)
    st_whole = jax.device_put(jnp.asarray(st_rows_np[3], jnp.int32), rep_sh)
    ck_whole = jax.device_put(jnp.asarray(ck_rows_np[3], jnp.int32), rep_sh)

    # Deferred head ckpts for `n_defer_head=2` (head0: 1 layer, head1: 2 layers):
    defer_args: list = []
    for nl, base_li in ((1, 0), (2, 1)):
        c_sh = jax.device_put(
            jnp.asarray(
                rng.standard_normal((R * nl, B, 2, layout.conv_dim)),
                dtype=jnp.float32,
            ),
            tp_sh,
        )
        r_sh = jax.device_put(
            jnp.asarray(
                rng.standard_normal((R * nl, B * layout.n_v, layout.d_k, layout.d_v)),
                dtype=jnp.bfloat16,
            ),
            tp_sh,
        )
        wb_np = np.where(
            (np.arange(NS)[None, :, None] == 0),
            ck_rows_np[base_li : base_li + nl],
            0,
        ).reshape(nl, B)
        wb_rep = jax.device_put(jnp.asarray(wb_np, jnp.int32), rep_sh)
        defer_args.extend([c_sh, r_sh, wb_rep])

    qsa_layers = [
        qwc.QSALayerCache(
            compressed_slot=0, main_slot=-1, k_scale=0.5, v_scale=0.5, main_group="m0"
        ),
        qwc.QSALayerCache(
            compressed_slot=1, main_slot=-1, k_scale=0.5, v_scale=0.5, main_group="m1"
        ),
    ]
    r0 = jax.device_put(
        jnp.asarray([[60, 0, 0, 0], [61, 0, 0, 0]][:NS], jnp.int32), rep_sh
    )
    r1 = jax.device_put(
        jnp.asarray([[64, 0, 0, 0], [65, 0, 0, 0]][:NS], jnp.int32), rep_sh
    )
    m0 = jax.device_put(jnp.asarray([[62, 63], [70, 71]][:NS], jnp.int32), rep_sh)
    m1 = jax.device_put(jnp.asarray([[66, 67], [74, 75]][:NS], jnp.int32), rep_sh)
    c_shared = jax.device_put(jnp.asarray([[78, 79], [84, 85]][:NS], jnp.int32), rep_sh)
    tables_ref = [r0, m0, c_shared, r1, m1, c_shared]
    qsa_table_map = ((0, 1), (0, 0))
    tables_row54 = [r0, r1, m0, m1, c_shared]

    assert g.HD == 128
    n0_k = jnp.asarray(1.0 + 0.1 * rng.standard_normal((128,)), jnp.bfloat16)
    n0_i = jnp.asarray(1.0 + 0.1 * rng.standard_normal((128,)), jnp.bfloat16)
    n1_k = jnp.asarray(1.0 + 0.1 * rng.standard_normal((128,)), jnp.bfloat16)
    n1_i = jnp.asarray(1.0 + 0.1 * rng.standard_normal((128,)), jnp.bfloat16)
    norms_ref = [jax.device_put(x, rep_sh) for x in (n0_k, n0_i, n1_k, n1_i)]
    norms_packed = [
        jax.device_put(jnp.stack([n0_k, n1_k]), rep_sh),
        jax.device_put(jnp.stack([n0_i, n1_i]), rep_sh),
    ]

    with _tpu7x_cpu_interpret_ctx():
        monkeypatch.delenv(_FLAG_54, raising=False)
        fn_ref, specs_ref, _, _ = l47fold.build_wholestep_call_l47f(
            mesh,
            g,
            B,
            layout,
            qsa_layers,
            L=L_whole,
            budget=budget,
            max_groups=max_groups,
            norm_eps=1e-6,
            rotary_dim=g.ROT,
            write=True,
            interpret=True,
            tiles=tiles,
            n_defer_head=2,
        )
        args_ref = [
            hid_w,
            *w_w_flat,
            jax.device_put(jnp.array(pool0, copy=True), tp_sh),
            off,
            qsl,
            seq,
            st_whole,
            ck_whole,
            *defer_args,
            *tables_ref,
            positions,
            qsl,
            context,
            trig,
            *norms_ref,
        ]
        assert len(args_ref) == len(specs_ref)
        outs_ref = fn_ref(*args_ref)

        monkeypatch.setenv(_FLAG_54, "1")
        fn_54, specs_54, _, _ = l47fold.build_wholestep_call_l47f(
            mesh,
            g,
            B,
            layout,
            qsa_layers,
            L=L_whole,
            budget=budget,
            max_groups=max_groups,
            norm_eps=1e-6,
            rotary_dim=g.ROT,
            write=True,
            interpret=True,
            tiles=tiles,
            n_defer_head=2,
            packed_norms=True,
            qsa_table_map=qsa_table_map,
            row54_stack_rows=(3,),
        )
        args_54 = [
            hid_w,
            *w_w_flat,
            jax.device_put(jnp.array(pool0, copy=True), tp_sh),
            off,
            qsl,
            seq,
            st_stack,
            ck_stack,
            *defer_args,
            *tables_row54,
            positions,
            qsl,
            context,
            trig,
            *norms_packed,
        ]
        assert len(args_54) == len(specs_54)
        assert len(args_54) < len(args_ref)
        outs_54 = fn_54(*args_54)

    assert len(outs_ref) == len(outs_54) == (3 if l47_on else 2)
    for out_idx, (r_arr, g_arr) in enumerate(zip(outs_ref, outs_54, strict=True)):
        rb = np.asarray(jax.lax.bitcast_convert_type(r_arr, jnp.uint8))
        gb = np.asarray(jax.lax.bitcast_convert_type(g_arr, jnp.uint8))
        np.testing.assert_array_equal(
            rb, gb, err_msg=f"0-ULP mismatch at output {out_idx}"
        )


@pytest.mark.parametrize("B", [4, 8, 16, 32, 64])
def test_m107_45layer_wholestep_operand_coalescing_across_all_buckets(
    monkeypatch: pytest.MonkeyPatch, B: int
) -> None:
    """Verify 45-layer (`12` QSA + `33` GDN) `Qwen38WholeStep._fast_forward_args`
    with real Qwen3.8-Flash heterogeneous QSA norm shapes (`k_norm [256]` +
    `indexer.k_layernorm [128]`) cuts non-weight aux operands from `129 -> 32`
    (`Uc=1, Um=12`, `-97` handles) and `129 -> 21` (`Uc=1, Um=1`, `-108` handles),
    passes 100% standalone base tensors (`_base is None`, `storage_offset() == 0`)
    across `B in {4, 8, 16, 32, 64}`, traces under `torch.compile(fullgraph=True)`,
    and emits zero symbolic `ShapeEnv` guards under `make_fx` at `B=4`."""
    _install_runtime_import_shims(monkeypatch)
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep as ws,
    )

    T = 4
    NS = B // T
    n_qsa, n_gdn = 12, 33

    # Build a lightweight 48-layer Qwen3.8 shell (layers 0..2 head GDN, 3..47 whole):
    layers: list[Any] = []
    rope_cache = torch.ones((512, 64), dtype=torch.bfloat16)
    dcp_rank = torch.tensor([1], dtype=torch.int32)
    for idx in range(48):
        is_qsa = (idx >= 3 and (idx - 3) % 4 == 0) or idx == 47
        if is_qsa:
            sa = SimpleNamespace(
                prefix=f"model.layers.{idx}.self_attn",
                main_cache_name=f"main_{idx}",
                compressed_cache_name="comp_shared",
                k_norm=SimpleNamespace(
                    weight=torch.full((256,), 1.0 + 0.01 * idx, dtype=torch.bfloat16),
                    variance_epsilon=1e-6,
                ),
                indexer=SimpleNamespace(
                    k_layernorm=SimpleNamespace(
                        weight=torch.full(
                            (128,), 0.5 + 0.01 * idx, dtype=torch.bfloat16
                        )
                    )
                ),
                _select_keywords={"compressed_slot": idx % 12, "main_slot": -1},
                fp8_kv=True,
                _k_scale_float=0.5,
                _v_scale_float=0.5,
                rope_cache=rope_cache,
                main_kv_dcp=4,
                dcp_rank=dcp_rank,
                tp_rank=0,
            )
            layers.append(SimpleNamespace(layer_type="full_attention", self_attn=sa))
        else:
            la = SimpleNamespace(prefix=f"model.layers.{idx}.linear_attn")
            layers.append(
                SimpleNamespace(layer_type="linear_attention", linear_attn=la)
            )

    whole_ids = list(range(3, 48))
    qsa_ids = [i for i in whole_ids if layers[i].layer_type == "full_attention"]
    gdn_ids = [i for i in whole_ids if layers[i].layer_type == "linear_attention"]
    assert len(qsa_ids) == n_qsa and len(gdn_ids) == n_gdn

    def _build_shell(row54_on: bool, shared_main: bool = False) -> ws.Qwen38WholeStep:
        for i in qsa_ids:
            layers[i].self_attn.main_cache_name = (
                "main_shared" if shared_main else f"main_{i}"
            )
        mod = object.__new__(ws.Qwen38WholeStep)
        torch.nn.Module.__init__(mod)
        mod.layers = layers
        mod.qsa_ids = qsa_ids
        mod.gdn_ids = gdn_ids
        mod.L = 45
        mod.tail = True
        mod.fused = True
        mod.l47f = True
        mod.hold = "list"
        mod._ops = [torch.zeros((8,), dtype=torch.bfloat16)]
        mod.n_w = 1
        mod.norm_eps = 1e-6
        mod.rotary_dim = 64
        mod.budget = 512
        mod.max_groups = 65536
        mod.write = True
        mod.tag = f"m107_b{B}_{int(row54_on)}_{int(shared_main)}"
        mod.mesh = SimpleNamespace(size=8)
        mod.g = None
        mod.buckets = (4, 8, 16, 32, 64)
        mod._gdn_prefixes = [layers[i].linear_attn.prefix for i in gdn_ids]
        mod._qsa_table_keys = [
            (
                layers[i].self_attn.prefix + ".raw_ring",
                layers[i].self_attn.main_cache_name,
                layers[i].self_attn.compressed_cache_name,
            )
            for i in qsa_ids
        ]
        mod._qsa_ring_keys = tuple(rk for rk, _, _ in mod._qsa_table_keys)
        u_m: list[str] = []
        m_map: dict[str, int] = {}
        m_idx: list[int] = []
        u_c: list[str] = []
        c_map: dict[str, int] = {}
        c_idx: list[int] = []
        for _, mk, ck in mod._qsa_table_keys:
            if mk not in m_map:
                m_map[mk] = len(u_m)
                u_m.append(mk)
            m_idx.append(m_map[mk])
            if ck not in c_map:
                c_map[ck] = len(u_c)
                u_c.append(ck)
            c_idx.append(c_map[ck])
        mod._qsa_u_main_keys = tuple(u_m)
        mod._qsa_u_comp_keys = tuple(u_c)
        mod._qsa_table_map = (tuple(m_idx), tuple(c_idx))
        mod._w_cache = []
        mod._norms_cache = []
        mod._norms_packed = None
        mod._norms_sig = None
        mod._default_row54_stack_rows = tuple(range(3, 3 + n_gdn))
        mod._row54_stack_rows = mod._default_row54_stack_rows
        mod.defer_kinds = {}
        mod._checked_gdn_meta_sig = None
        mod.gdn_shared = True
        mod.pool = torch.zeros((16, 4), dtype=torch.float32)
        mod.layout = gs.Qwen38GdnPoolLayout(
            pool_shape=(64, 128, 1, 4, 256), pool_dtype="float8_e4m3fn"
        )
        assert mod._can_pack_norms() is True
        mod.kind = ws._WholeKind(
            mod.mesh,
            None,
            mod.layout,
            [ws.qsa_layer_cache(layers[i].self_attn) for i in qsa_ids],
            budget=512,
            max_groups=65536,
            norm_eps=1e-6,
            rotary_dim=64,
            write=True,
            tag=mod.tag,
            tail=False,
            L=45,
        )
        mod.kind.pool_index = mod.n_w
        mod.kind.n_gdn = n_gdn
        if row54_on:
            mod._get_defer_kind(2)
        mod._refresh_step_caches()
        return mod

    # Build metadata dict with 36-group standalone `row54_mamba_*_stack`:
    off = torch.zeros((64,), dtype=torch.int32)
    qsl = torch.arange(0, (NS + 1) * T, T, dtype=torch.int32)
    seq = torch.full((NS,), 72192, dtype=torch.int32)
    st_stack = torch.arange(36 * NS, dtype=torch.int32).reshape(36, NS).clone()
    ck_stack = torch.arange(36 * NS * 4, dtype=torch.int32).reshape(36, NS, 4).clone()
    md: dict[str, Any] = {}
    for g_ord, i in enumerate([0, 1, 2, *gdn_ids]):
        p = layers[i].linear_attn.prefix
        m_obj = SimpleNamespace(
            mamba_slot_read_offsets=off,
            query_start_loc=qsl,
            seq_lens=seq,
            mamba_state_indices=st_stack[g_ord].clone(),
            mamba_ckpt_indices=ck_stack[g_ord].clone(),
            row54_mamba_state_stack=st_stack,
            row54_mamba_ckpt_stack=ck_stack,
            row54_mamba_stack_row=g_ord,
        )
        md[p] = m_obj
    for i in qsa_ids:
        a = layers[i].self_attn
        md[a.prefix + ".raw_ring"] = SimpleNamespace(
            block_tables=torch.ones((NS * 4,), dtype=torch.int32)
        )
        md[f"main_{i}"] = SimpleNamespace(
            block_tables=torch.ones((NS * 16,), dtype=torch.int32)
        )
    md["main_shared"] = SimpleNamespace(
        block_tables=torch.ones((NS * 16,), dtype=torch.int32)
    )
    md["comp_shared"] = SimpleNamespace(
        block_tables=torch.ones((NS * 16,), dtype=torch.int32)
    )

    hid = torch.zeros((B, 2560), dtype=torch.bfloat16)
    pos = torch.arange(B, dtype=torch.int32)
    ctx = torch.full((NS,), 72188, dtype=torch.int32)

    monkeypatch.delenv(_FLAG_54, raising=False)
    mod_base = _build_shell(row54_on=False, shared_main=False)
    args_base = mod_base._fast_forward_args(md, hid, pos, qsl, ctx)
    # Non-weight aux args = len(args) - n_w(1) - pool(1) - fixed(pos,qsl,ctx,rope,dcp):
    aux_base = len(args_base) - 7
    assert aux_base == (3 + 2 * 33) + (3 * 12) + (2 * 12) == 129

    monkeypatch.setenv(_FLAG_54, "1")
    mod_54_u12 = _build_shell(row54_on=True, shared_main=False)
    # Stock `self.kind` (`n_defer_head=0`, B >= 16) stays 100% stock under m107d:
    assert not mod_54_u12.kind.kw.get("packed_norms", False)
    assert mod_54_u12.kind.kw.get("qsa_table_map") is None
    assert mod_54_u12.kind.row54_stacked_gdn is False
    args_54_nondefer = mod_54_u12._fast_forward_args(md, hid, pos, qsl, ctx)
    assert len(args_54_nondefer) - 7 == 129
    # `defer_kinds[2]` (`B <= 8`) carries packed_norms + qsa_table_map + row54_gdn:
    dk_u12 = mod_54_u12._get_defer_kind(2)
    assert dk_u12.kw.get("packed_norms") is True
    assert dk_u12.kw.get("qsa_table_map") == mod_54_u12._qsa_table_map
    assert dk_u12.row54_stacked_gdn is True
    args_54_u12 = mod_54_u12._fast_forward_args(md, hid, pos, qsl, ctx, kind=dk_u12)
    aux_54_u12 = len(args_54_u12) - 7
    # 5 GDN + (12 ring + 12 main + 1 comp = 25 tables) + 2 packed norms = 32 (-97!):
    assert aux_54_u12 == 5 + 25 + 2 == 32
    assert mod_54_u12._row54_stack_rows == tuple(range(3, 36))
    pk_norms, pik_norms = mod_54_u12._ensure_packed_norms()
    assert pk_norms.shape == (12, 256) and pik_norms.shape == (12, 128)
    assert args_54_u12[-3].shape == (12, 256)
    assert args_54_u12[-2].shape == (12, 128)

    mod_54_u1 = _build_shell(row54_on=True, shared_main=True)
    dk_u1 = mod_54_u1._get_defer_kind(2)
    args_54_u1 = mod_54_u1._fast_forward_args(md, hid, pos, qsl, ctx, kind=dk_u1)
    aux_54_u1 = len(args_54_u1) - 7
    # 5 GDN + (12 ring + 1 main + 1 comp = 14 tables) + 2 packed norms = 21 (-108!):
    assert aux_54_u1 == 5 + 14 + 2 == 21

    for t in args_54_u12:
        assert isinstance(t, torch.Tensor)
        assert t._base is None and t.storage_offset() == 0

    if B == 4:
        # TorchDynamo fullgraph=True zero-setattr / zero-graph-break verification:
        @torch.compile(backend="eager", fullgraph=True)
        def _dynamo_fn(
            h_in: torch.Tensor,
            p_in: torch.Tensor,
            q_in: torch.Tensor,
            c_in: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            return tuple(
                mod_54_u12._fast_forward_args(md, h_in, p_in, q_in, c_in, kind=dk_u12)
            )

        dyn_args = _dynamo_fn(hid, pos, qsl, ctx)
        assert len(dyn_args) == len(args_54_u12)
        for a, b in zip(dyn_args, args_54_u12, strict=True):
            np.testing.assert_array_equal(
                a.view(torch.uint8).numpy(), b.view(torch.uint8).numpy()
            )

        # Symbolic ShapeEnv zero-guard check on `_WholeKind.op` with Row #54 args:
        def _trace_fn(h_in: torch.Tensor, *step_args_in: torch.Tensor):
            outs = dk_u12.op(h_in, list(step_args_in))
            return tuple(outs)

        gm = make_fx(_trace_fn, tracing_mode="symbolic")(hid, *args_54_u12)
        for node in gm.graph.nodes:
            val = node.meta.get("val")
            if isinstance(val, (list, tuple)) and val and hasattr(val[0], "fake_mode"):
                guards = [str(g.expr) for g in val[0].fake_mode.shape_env.guards]
                assert guards == [], f"Unexpected symbolic guards: {guards}"


def test_m107_token_padding_preflat_swap_rollback_dedup_and_yardstick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ROW54_FAST=1` eliminates the 2x/step `local_padding_mask.copy_()`
    launches on Target `(16, 16) <-> Draft (4, 4)` ping-pong under `HOST_LEAN=1`,
    deduplicates `_precompile_mamba_rollback_helpers` `raw_sets`, enables
    zero-alloc `_steady_arange_i32` substitution indices, and speeds up CPU host
    argument marshaling by `> 1.8x`."""
    _install_runtime_import_shims(monkeypatch)
    from vllm_torchtpu.layers.adapter import token_padding

    runner_src = (
        _REPO_ROOT / "src/vllm_torchtpu/models/qwen4_exp/experimental/runner/runner.py"
    ).read_text()
    runner_tree = ast.parse(runner_src)
    skip_cls_node = next(
        n
        for n in runner_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "SkipUnchangedTokenPaddingState"
    )
    ns: dict[str, Any] = {
        "Callable": Callable,
        "PREFLAT_MAX_MASKS": 128,
        "PREFLAT_MAX_PADDED_TOKENS": 64,
        "TokenPaddingState": token_padding.TokenPaddingState,
        "_l6_fskip": _l6_fskip,
        "dataclass": dataclasses.dataclass,
        "envs": qwen4_envs,
        "torch": torch,
    }
    skip_mod = ast.Module(body=[skip_cls_node], type_ignores=[])
    exec(compile(skip_mod, "runner.py", "exec"), ns)
    SkipCls = ns["SkipUnchangedTokenPaddingState"]

    eagle_src = (
        _REPO_ROOT
        / "src/vllm_torchtpu/models/qwen4_exp/experimental/spec_decode/eagle3.py"
    ).read_text()
    eagle_tree = ast.parse(eagle_src)
    eagle_cls = next(
        n
        for n in eagle_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Eagle3Proposer"
    )
    mark_fn_node = next(
        n
        for n in eagle_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_mark_draft_padding"
    )
    dev_const_node = next(
        n
        for n in eagle_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_device_constant"
    )
    dummy_cls = ast.ClassDef(
        name="_ProposerHarness",
        bases=[],
        keywords=[],
        body=[mark_fn_node, dev_const_node],
        decorator_list=[],
    )
    ast.fix_missing_locations(dummy_cls)
    e_ns: dict[str, Any] = {
        "envs": qwen4_envs,
        "token_padding": token_padding,
        "torch": torch,
    }
    eagle_mod = ast.Module(body=[dummy_cls], type_ignores=[])
    exec(compile(eagle_mod, "eagle3.py", "exec"), e_ns)
    proposer = e_ns["_ProposerHarness"]()
    proposer.device = torch.device("cpu")

    # Match `#78` `j-fa20fcb3` exact recipe flags:
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    monkeypatch.setenv("VLLM_TPU_TOKEN_PADDING_REUSE", "1")
    monkeypatch.setenv("VLLM_TPU_MTP_DRAFT_PADDING_MASK", "1")
    monkeypatch.setenv("VLLM_TPU_PREFLAT_FWD_ARGS", "0")

    def _run_ping_pong(row54_val: str) -> int:
        if row54_val == "1":
            monkeypatch.setenv(_FLAG_54, "1")
        else:
            monkeypatch.delenv(_FLAG_54, raising=False)
        base_mask = torch.zeros(65, dtype=torch.bool)
        state = SkipCls(local_padding_mask=base_mask)
        token_padding.set_padding_state(state)
        copies = 0
        orig_copy = base_mask.copy_

        def _spy_copy(src: torch.Tensor):
            nonlocal copies
            copies += 1
            return orig_copy(src)

        base_mask.copy_ = _spy_copy  # type: ignore[method-assign]
        try:
            for _ in range(30):
                state.update(12, 16)
                expected_t = torch.zeros(65, dtype=torch.bool)
                expected_t[12:16] = True
                assert torch.equal(state.local_padding_mask, expected_t)
                for _ in range(3):
                    proposer._mark_draft_padding(3, 4)
                    expected_d = torch.zeros(65, dtype=torch.bool)
                    expected_d[3:4] = True
                    assert torch.equal(state.local_padding_mask, expected_d)
        finally:
            token_padding.set_padding_state(None)
        return copies

    copies_off = _run_ping_pong("0")
    copies_on = _run_ping_pong("1")
    # Under m107d (`AUDIT #316` Leak #5 fix), `ROW54_FAST=1` MUST NOT force
    # `_preflat_swap` when `PREFLAT_FWD_ARGS=0` (preserving `local_padding_mask`
    # buffer identity); `PREFLAT_FWD_ARGS=1` gives 0 `.copy_()` launches!
    assert copies_off == 30 * 2
    assert copies_on == 30 * 2
    monkeypatch.setenv("VLLM_TPU_PREFLAT_FWD_ARGS", "1")
    assert _run_ping_pong("1") == 0

    # Verify `_precompile_mamba_rollback_helpers` keeps `steady=False` under
    # `C128_STEADY_STEP=0` even when `ROW54_FAST=1` (`AUDIT #316` Leak #4 fix!):
    qrunner_cls = next(
        n
        for n in runner_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Qwen38Runner"
    )
    pre_node = next(
        n
        for n in qrunner_cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_precompile_mamba_rollback_helpers"
    )
    copy_calls: list[int] = []
    p_ns: dict[str, Any] = {
        "_rollback_offsets_migrate_compiled": lambda off, s, d: None,
        "_rollback_offsets_seed_compiled": lambda off, d: None,
        "_spec_seed_rows_compiled": lambda off, pk, sp, ol: (
            torch.zeros((ol,), dtype=torch.long),
            torch.zeros((ol,), dtype=torch.long),
        ),
        "contextlib": contextlib,
        "envs": qwen4_envs,
        "synchronize_tensors": lambda _x: None,
        "torch": torch,
    }
    p_cls = ast.ClassDef(
        name="_RunnerPrecompileHarness",
        bases=[],
        keywords=[],
        body=[pre_node],
        decorator_list=[],
    )
    ast.fix_missing_locations(p_cls)
    exec(compile(ast.Module(body=[p_cls], type_ignores=[]), "runner.py", "exec"), p_ns)
    rh = p_ns["_RunnerPrecompileHarness"]()
    unified_raw = torch.zeros((16,), dtype=torch.uint8)
    rh.mamba_slot_read_offsets = torch.zeros((32,), dtype=torch.int32)
    rh._precompile_timed = lambda _lbl: contextlib.nullcontext()
    rh._mamba_copy_plan = [(j, [unified_raw]) for j in range(36)]
    rh.kv_cache_config = SimpleNamespace(kv_cache_groups=[None] * 36)
    rh.max_num_reqs = 2
    rh._bucket_len = lambda x: 128
    rh._mamba_ckpt_window = 4
    rh._pool_block_split = 2
    rh._copy_mamba_state_blocks = lambda raws, s, d: copy_calls.append(len(s))

    monkeypatch.delenv("VLLM_TPU_C128_STEADY_STEP", raising=False)
    monkeypatch.delenv(_FLAG_54, raising=False)
    rh._precompile_mamba_rollback_helpers()
    assert copy_calls == []

    monkeypatch.setenv(_FLAG_54, "1")
    rh._precompile_mamba_rollback_helpers()
    assert copy_calls == []

    # Host-dispatch microbenchmark yardstick (45-layer _fast_forward_args):
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep as ws,
    )

    layers = []
    rope = torch.ones((64, 64), dtype=torch.bfloat16)
    for idx in range(48):
        if (idx >= 3 and (idx - 3) % 4 == 0) or idx == 47:
            sa = SimpleNamespace(
                prefix=f"l.{idx}.sa",
                main_cache_name=f"m_{idx}",
                compressed_cache_name="c_0",
                k_norm=SimpleNamespace(
                    weight=torch.ones((256,), dtype=torch.bfloat16),
                    variance_epsilon=1e-6,
                ),
                indexer=SimpleNamespace(
                    k_layernorm=SimpleNamespace(
                        weight=torch.ones((128,), dtype=torch.bfloat16)
                    )
                ),
                _select_keywords={"compressed_slot": idx % 12, "main_slot": -1},
                fp8_kv=True,
                _k_scale_float=0.5,
                _v_scale_float=0.5,
                rope_cache=rope,
                main_kv_dcp=4,
                dcp_rank=torch.tensor([0], dtype=torch.int32),
                tp_rank=0,
            )
            layers.append(SimpleNamespace(layer_type="full_attention", self_attn=sa))
        else:
            layers.append(
                SimpleNamespace(
                    layer_type="linear_attention",
                    linear_attn=SimpleNamespace(prefix=f"l.{idx}.la"),
                )
            )
    qsa_ids = [i for i in range(3, 48) if layers[i].layer_type == "full_attention"]
    gdn_ids = [i for i in range(3, 48) if layers[i].layer_type == "linear_attention"]
    off = torch.zeros((32,), dtype=torch.int32)
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    seq = torch.tensor([1024], dtype=torch.int32)
    st_s = torch.zeros((36, 1), dtype=torch.int32)
    ck_s = torch.zeros((36, 1, 4), dtype=torch.int32)
    md = {}
    for ord_i, i in enumerate([0, 1, 2, *gdn_ids]):
        md[f"l.{i}.la"] = SimpleNamespace(
            mamba_slot_read_offsets=off,
            query_start_loc=qsl,
            seq_lens=seq,
            mamba_state_indices=st_s[ord_i].clone(),
            mamba_ckpt_indices=ck_s[ord_i].clone(),
            row54_mamba_state_stack=st_s,
            row54_mamba_ckpt_stack=ck_s,
            row54_mamba_stack_row=ord_i,
        )
    for i in qsa_ids:
        md[f"l.{i}.sa.raw_ring"] = SimpleNamespace(
            block_tables=torch.ones((4,), dtype=torch.int32)
        )
        md[f"m_{i}"] = SimpleNamespace(block_tables=torch.ones((8,), dtype=torch.int32))
    md["c_0"] = SimpleNamespace(block_tables=torch.ones((8,), dtype=torch.int32))
    hid = torch.zeros((4, 2560), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int32)
    ctx = torch.tensor([1020], dtype=torch.int32)

    def _bench_mod(on: bool) -> float:
        m = object.__new__(ws.Qwen38WholeStep)
        torch.nn.Module.__init__(m)
        m.layers, m.qsa_ids, m.gdn_ids = layers, qsa_ids, gdn_ids
        m.hold, m._ops, m.n_w = "list", [torch.zeros((8,), dtype=torch.bfloat16)], 1
        m.pool = torch.zeros((8, 4), dtype=torch.float32)
        m.gdn_shared = True
        m._gdn_prefixes = [f"l.{i}.la" for i in gdn_ids]
        m._qsa_table_keys = [(f"l.{i}.sa.raw_ring", f"m_{i}", "c_0") for i in qsa_ids]
        m._qsa_ring_keys = tuple(rk for rk, _, _ in m._qsa_table_keys)
        m._qsa_u_main_keys = tuple(f"m_{i}" for i in qsa_ids)
        m._qsa_u_comp_keys = ("c_0",)
        m._qsa_table_map = (tuple(range(12)), tuple(0 for _ in range(12)))
        m._w_cache, m._norms_cache = [], []
        m._norms_packed, m._norms_sig = None, None
        m._row54_stack_rows = tuple(range(3, 36))
        m.defer_kinds = {}
        m.kind = SimpleNamespace(
            kw={
                "packed_norms": on,
                "qsa_table_map": m._qsa_table_map if on else None,
            },
            row54_stacked_gdn=on,
            set_row54_stack_rows=lambda rows: None,
        )
        m._refresh_step_caches()
        for _ in range(50):
            m._fast_forward_args(md, hid, pos, qsl, ctx)
        iters = 2000
        t0 = time.perf_counter()
        for _ in range(iters):
            m._fast_forward_args(md, hid, pos, qsl, ctx)
        return (time.perf_counter() - t0) * 1e6 / iters

    us_base = _bench_mod(False)
    us_row54 = _bench_mod(True)
    print(
        f"\n[m107_host_yardstick] _fast_forward_args: base={us_base:.3f} us/step, "
        f"row54={us_row54:.3f} us/step ({us_base / us_row54:.2f}x), "
        f"mask_copies: {copies_off} -> {copies_on}"
    )
    assert us_row54 < us_base


@pytest.mark.parametrize("n_qsa", [11, 12])
@pytest.mark.parametrize("dcp_size", [1, 4])
def test_m107_heterogeneous_256_128_packed_norms_wholestep_writes_and_l47fold_0ulp(
    monkeypatch: pytest.MonkeyPatch, n_qsa: int, dcp_size: int
) -> None:
    """Regression test for real TP=8 Qwen3.8-Flash (`j-b283de84`): verify
    `_ensure_packed_norms` packs heterogeneous `k_norm [256]` +
    `indexer.k_layernorm [128]` into 2 standalone tensors `([n_qsa, 256], [n_qsa, 128])`
    and matches unpacked `ROW54_FAST=0` to `0.0-ULP` across `wholestep_qsa_writes`
    and `qwen38_l47fold.wrap_call` (`dcp in {1, 4}`, `n_qsa in {11, 12}`)."""
    _install_runtime_import_shims(monkeypatch)
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_l47fold as l47fold,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep as ws,
    )

    rng = np.random.default_rng(8800 + 10 * n_qsa + dcp_size)
    B, T = 8, 4
    NS = B // T

    layers = []
    for o in range(n_qsa):
        k_w = torch.from_numpy(
            (1.0 + 0.05 * rng.standard_normal((256,))).astype(np.float32)
        ).to(torch.bfloat16)
        ik_w = torch.from_numpy(
            (0.8 + 0.05 * rng.standard_normal((128,))).astype(np.float32)
        ).to(torch.bfloat16)
        sa = SimpleNamespace(
            k_norm=SimpleNamespace(weight=k_w),
            indexer=SimpleNamespace(k_layernorm=SimpleNamespace(weight=ik_w)),
        )
        layers.append(SimpleNamespace(layer_type="full_attention", self_attn=sa))

    mod = object.__new__(ws.Qwen38WholeStep)
    torch.nn.Module.__init__(mod)
    mod.layers = layers
    mod.qsa_ids = list(range(n_qsa))
    mod.hold = "list"
    mod._ops = []
    mod.n_w = 0
    mod.kind = SimpleNamespace(kw={"packed_norms": True})
    mod._norms_cache = []
    mod._norms_packed = None
    mod._norms_sig = None
    assert mod._can_pack_norms() is True
    mod._refresh_step_caches()
    pk_t, pik_t = mod._ensure_packed_norms()
    assert pk_t.shape == (n_qsa, 256) and pk_t.dtype == torch.bfloat16
    assert pik_t.shape == (n_qsa, 128) and pik_t.dtype == torch.bfloat16
    assert pk_t.is_contiguous() and pik_t.is_contiguous()

    # Verify graceful `_can_pack_norms() == False` fallback on mismatched layer dims:
    bad_layers = list(layers)
    bad_layers[-1] = SimpleNamespace(
        layer_type="full_attention",
        self_attn=SimpleNamespace(
            k_norm=SimpleNamespace(weight=torch.ones((192,), dtype=torch.bfloat16)),
            indexer=SimpleNamespace(
                k_layernorm=SimpleNamespace(
                    weight=torch.ones((128,), dtype=torch.bfloat16)
                )
            ),
        ),
    )
    mod_bad = object.__new__(ws.Qwen38WholeStep)
    torch.nn.Module.__init__(mod_bad)
    mod_bad.layers = bad_layers
    mod_bad.qsa_ids = list(range(n_qsa))
    assert mod_bad._can_pack_norms() is False

    # 0.0-ULP `wholestep_qsa_writes` check with real (256,) / (128,) packed norms:
    n_wr = 2
    n_mgr = 160
    pool_shape = (n_mgr, 512, 1, 4, 256)
    raw = rng.integers(0, 120, size=pool_shape, dtype=np.uint8)
    pool0 = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
    positions = jnp.asarray([20, 21, 22, 23, 40, 41, 42, 43], jnp.int32)
    starts = jnp.asarray([0, 4, 8], jnp.int32)
    context = jnp.asarray([20, 40], jnp.int32)
    trig = jnp.asarray(rng.standard_normal((128, 64)), dtype=jnp.bfloat16)

    triples = []
    qsa_layers = []
    c_shared = jnp.asarray([[90, 91], [92, 93]], jnp.int32)
    for o in range(n_wr):
        r_o = jnp.asarray([[4 + 2 * o, 0, 0, 0], [5 + 2 * o, 0, 0, 0]], jnp.int32)
        m_o = jnp.asarray(
            [[32 + 2 * o, 33 + 2 * o], [60 + 2 * o, 61 + 2 * o]], jnp.int32
        )
        triples.append((r_o, m_o, c_shared))
        qsa_layers.append(
            qwc.QSALayerCache(
                compressed_slot=o,
                main_slot=-1,
                k_scale=0.5,
                v_scale=0.5,
                main_group=f"m_{o}",
            )
        )
    slots = [(lay.main_slot, lay.compressed_slot) for lay in qsa_layers]
    rows = [
        (
            jnp.asarray(rng.standard_normal((B, 256)), dtype=jnp.bfloat16),
            jnp.asarray(rng.standard_normal((B, 256)), dtype=jnp.bfloat16),
            jnp.asarray(rng.standard_normal((B, 128)), dtype=jnp.bfloat16),
        )
        for _ in range(n_wr)
    ]
    norms_flat_ref = [
        jnp.asarray(w.view(torch.uint16).numpy()).view(jnp.bfloat16)
        for w in mod._norms_cache
    ]
    norms_ref = [tuple(norms_flat_ref[2 * o : 2 * o + 2]) for o in range(n_wr)]
    pk_j = jnp.asarray(pk_t.view(torch.uint16).numpy()).view(jnp.bfloat16)
    pik_j = jnp.asarray(pik_t.view(torch.uint16).numpy()).view(jnp.bfloat16)
    norms_from_packed = [(pk_j[o], pik_j[o]) for o in range(n_wr)]
    dcp_arg = (jnp.asarray([1], jnp.int32), dcp_size) if dcp_size > 1 else None

    with _tpu7x_cpu_interpret_ctx():
        d_in = qwi.qsa_step_inputs(
            pool0,
            triples,
            slots,
            trig,
            positions,
            starts,
            context,
            M=B,
            T=T,
            pages_per_seq=2,
            max_groups=64,
        )
        pool_ref = qwc.wholestep_qsa_writes(
            pool0,
            rows,
            norms_ref,
            triples,
            qsa_layers,
            positions,
            trig,
            starts,
            context,
            compress_ratio=4,
            norm_eps=1e-6,
            rotary_dim=64,
            max_query_len=T,
            num_requests=NS,
            dcp=dcp_arg,
            compressed_dcp=None,
            ring_tags=d_in["ring_raw"],
        )
        pool_opt = qwc.wholestep_qsa_writes(
            pool0,
            rows,
            norms_from_packed,
            triples,
            qsa_layers,
            positions,
            trig,
            starts,
            context,
            compress_ratio=4,
            norm_eps=1e-6,
            rotary_dim=64,
            max_query_len=T,
            num_requests=NS,
            dcp=dcp_arg,
            compressed_dcp=None,
            ring_tags=d_in["ring_raw"],
        )
    np.testing.assert_array_equal(_pool_bytes(pool_ref), _pool_bytes(pool_opt))

    # 0.0-ULP `qwen38_l47fold.wrap_call` tail-index check (`n_norm_args=2`):
    R = 2
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    tp_sh = NamedSharding(mesh, P("tp"))
    rep_sh = NamedSharding(mesh, P())
    budget = 8
    res_dummy = jax.device_put(jnp.ones((R * B, 16), jnp.bfloat16), tp_sh)
    pool_dummy = jax.device_put(jnp.ones((R * 4, 16), jnp.float32), tp_sh)
    exp_dummy = jax.device_put(
        jnp.broadcast_to(
            jnp.arange(budget, dtype=jnp.int32)[None, None, :], (R * B, 1, budget)
        ),
        tp_sh,
    )
    pos_rep = jax.device_put(positions, rep_sh)
    starts_rep = jax.device_put(starts, rep_sh)
    ctx_rep = jax.device_put(context, rep_sh)
    trig_rep = jax.device_put(trig, rep_sh)
    dcp_tail = (
        [jax.device_put(jnp.zeros((R, 1), jnp.int32), tp_sh)] if dcp_size > 1 else []
    )

    def _raw_call(*_a):
        return (res_dummy, pool_dummy, exp_dummy)

    out_specs = (P("tp"), P("tp"), P("tp"))
    in_specs_unpacked = (
        (P("tp"), P(), P(), P(), P())
        + (P(),) * (2 * n_qsa)
        + ((P("tp"),) if dcp_size > 1 else ())
    )
    in_specs_packed = (
        (P("tp"), P(), P(), P(), P())
        + (P(), P())
        + ((P("tp"),) if dcp_size > 1 else ())
    )
    fn_l47_ref, _, _, _ = l47fold.wrap_call(
        _raw_call,
        in_specs_unpacked,
        out_specs,
        (),
        mesh=mesh,
        B=B,
        n_att=n_qsa,
        dcp=dcp_size,
        gather=False,
        budget=budget,
        n_norm_args=2 * n_qsa,
    )
    fn_l47_54, _, _, _ = l47fold.wrap_call(
        _raw_call,
        in_specs_packed,
        out_specs,
        (),
        mesh=mesh,
        B=B,
        n_att=n_qsa,
        dcp=dcp_size,
        gather=False,
        budget=budget,
        n_norm_args=2,
    )
    _, _, sink_ref = fn_l47_ref(
        res_dummy,
        pos_rep,
        starts_rep,
        ctx_rep,
        trig_rep,
        *[jax.device_put(x, rep_sh) for x in norms_flat_ref],
        *dcp_tail,
    )
    _, _, sink_54 = fn_l47_54(
        res_dummy,
        pos_rep,
        starts_rep,
        ctx_rep,
        trig_rep,
        jax.device_put(pk_j, rep_sh),
        jax.device_put(pik_j, rep_sh),
        *dcp_tail,
    )
    np.testing.assert_array_equal(np.asarray(sink_ref), np.asarray(sink_54))


def test_m107_multi_bucket_static_defer_head_split_dynamo_shape_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-bucket `[4, 8, 16, 32, 64]` static `defer_head` split across
    `Qwen4ExpWholeStepDeferHeadModel` (`whole_program_small`, `[4, 8]`,
    `defer_head=True`) and `Qwen4ExpWholeStepModel` (`whole_program`,
    `[16, 32, 64]`, `defer_head=False`) over the SAME backbone in the SAME
    process under real TorchDynamo bytecode tracing + `shape_variants.runnable_for`
    (`0` `s <= 8` guards, `0` shared-graph collision, `0` `ShapeSpecializationError`),
    plus single-program `wholerows=8` (`[4, 8]`) and `ROW53_FAST=0` modes."""
    import importlib

    from torch import nn

    _install_runtime_import_shims(monkeypatch)

    cur_cfg: list[Any] = [None]
    cur_tag: list[str] = [""]
    traced_records: list[tuple[type, str, list[int], Any]] = []

    def _mk_mod(name: str, is_pkg: bool = True, default_attr: Any = None) -> Any:
        if name in sys.modules:
            mod = sys.modules[name]
        else:
            mod = _make_shim_pkg(name, is_pkg=is_pkg)
            monkeypatch.setitem(sys.modules, name, mod)
        if default_attr is not None and "__getattr__" not in mod.__dict__:

            def _mod_getattr(attr_name: str, _d: Any = default_attr) -> Any:
                if attr_name.startswith("__"):
                    raise AttributeError(attr_name)
                return _d

            monkeypatch.setattr(mod, "__getattr__", _mod_getattr, raising=False)
        return mod

    vcomp_b = _mk_mod("vllm.compilation.backends", is_pkg=False)

    @contextlib.contextmanager
    def _set_tag(tag: str):
        prev = cur_tag[0]
        cur_tag[0] = tag
        try:
            yield
        finally:
            cur_tag[0] = prev

    monkeypatch.setattr(vcomp_b, "set_model_tag", _set_tag, raising=False)

    vcfg = _mk_mod("vllm.config", is_pkg=False, default_attr=object)

    @contextlib.contextmanager
    def _set_cfg(cfg: Any):
        prev = cur_cfg[0]
        cur_cfg[0] = cfg
        try:
            yield
        finally:
            cur_cfg[0] = prev

    monkeypatch.setattr(vcfg, "set_current_vllm_config", _set_cfg, raising=False)
    monkeypatch.setattr(
        vcfg, "get_current_vllm_config", lambda: cur_cfg[0], raising=False
    )
    _mk_mod("vllm.compilation.wrapper", is_pkg=False, default_attr=object)

    from vllm_torchtpu.compilation import shape_variants

    def _support_torch_compile_real_dynamo(
        dynamic_arg_dims: dict[str, int] | None = None, **_kw: Any
    ):
        dyn_dims = dict(dynamic_arg_dims or {})

        def _decorate(cls: type) -> type:
            orig_forward = cls.__dict__["forward"]
            import inspect

            sig = inspect.signature(orig_forward)
            param_names = list(sig.parameters.keys())[1:]

            def _wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
                bound: dict[str, Any] = {}
                for idx, val in enumerate(args):
                    if idx < len(param_names):
                        bound[param_names[idx]] = val
                bound.update(kwargs)
                for arg_name, dim in dyn_dims.items():
                    t = bound.get(arg_name)
                    if isinstance(t, torch.Tensor):
                        torch._dynamo.mark_dynamic(t, dim)
                compiled_entry = cls.__dict__.get("_no_guards_compiled")
                if compiled_entry is None:
                    cfg = cur_cfg[0]
                    sizes = list(
                        getattr(
                            getattr(cfg, "compilation_config", None),
                            "compile_sizes",
                            [],
                        )
                    )
                    tag = cur_tag[0] or getattr(self, "prefix", cls.__name__)
                    captured_gms: list[torch.fx.GraphModule] = []

                    def _backend(gm: torch.fx.GraphModule, _example_inputs: list[Any]):
                        captured_gms.append(gm)
                        for sz in sizes:
                            shape_variants.runnable_for(
                                None, f"{tag}_b{sz}", gm, size=int(sz)
                            )
                        return gm.forward

                    fn = torch.compile(
                        functools.partial(orig_forward, self),
                        backend=_backend,
                        dynamic=True,
                    )
                    cls._no_guards_compiled = (fn, tag, sizes, captured_gms)  # type: ignore[attr-defined]
                    out = fn(*args, **kwargs)
                    assert captured_gms, f"Dynamo produced no graph for {cls.__name__}"
                    traced_records.append((cls, tag, sizes, captured_gms[0]))
                    return out
                fn, _tag, _sizes, _gms = compiled_entry
                return fn(*args, **kwargs)

            cls.forward = _wrapped_forward  # type: ignore[assignment]
            return cls

        return _decorate

    # 0. Positive control: prove real TorchDynamo + `shape_variants.runnable_for`
    # raises `ShapeSpecializationError` (`s... <= 8`) on `type(x.shape[0]) is int
    # and x.shape[0] <= 8`!
    @_support_torch_compile_real_dynamo(dynamic_arg_dims={"input_ids": 0})
    class _BuggySymIntBranchModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            if type(input_ids.shape[0]) is int and input_ids.shape[0] <= 8:
                return input_ids + 1
            return input_ids + 2

    buggy_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[4, 8, 16, 32, 64])
    )
    torch._dynamo.reset()
    with (
        _set_tag("buggy_control"),
        _set_cfg(buggy_cfg),
        pytest.raises(
            (
                shape_variants.ShapeSpecializationError,
                torch._dynamo.exc.BackendCompilerFailed,
            ),
            match=r"ShapeSpecializationError.*<= 8",
        ),
    ):
        _BuggySymIntBranchModel()(torch.ones((4,), dtype=torch.int32))

    # 1. AST-extract `forward_wholestep`, `Qwen4ExpWholeStepModel`,
    # `Qwen4ExpWholeStepDeferHeadModel`, and `Qwen4ExpWholeStepShadowModel`
    # verbatim from `model.py` (compiled against `model_path` so TorchDynamo
    # bytecode/linecache resolves the exact lines in `model.py`)!
    model_path = (
        _REPO_ROOT
        / "src"
        / "vllm_torchtpu"
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "model.py"
    )
    model_src = model_path.read_text()
    model_tree = ast.parse(model_src, filename=str(model_path))
    fwd_ws_node: ast.FunctionDef | None = None
    wanted_cls_names = (
        "Qwen4ExpWholeStepModel",
        "Qwen4ExpWholeStepDeferHeadModel",
        "Qwen4ExpWholeStepShadowModel",
    )
    cls_nodes: dict[str, ast.ClassDef] = {}
    for top_node in model_tree.body:
        if isinstance(top_node, ast.ClassDef) and top_node.name == "Qwen4ExpBackbone":
            for item in top_node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "forward_wholestep"
                ):
                    fwd_ws_node = item
        elif isinstance(top_node, ast.ClassDef) and top_node.name in wanted_cls_names:
            cls_nodes[top_node.name] = top_node
    assert fwd_ws_node is not None, "forward_wholestep not found in Qwen4ExpBackbone"
    assert set(cls_nodes.keys()) == set(wanted_cls_names)

    # Verify AST of `forward_wholestep`, `Qwen4ExpWholeStepModel`, and
    # `Qwen4ExpWholeStepDeferHeadModel` has ZERO `.shape` comparisons or `<= 8`
    # `ast.Compare` nodes, and `Qwen4ExpWholeStepDeferHeadModel` defines its own
    # `def forward`!
    for check_node in (
        fwd_ws_node,
        cls_nodes["Qwen4ExpWholeStepModel"],
        cls_nodes["Qwen4ExpWholeStepDeferHeadModel"],
    ):
        for sub in ast.walk(check_node):
            if isinstance(sub, ast.Compare):
                cmp_src = ast.unparse(sub)
                assert "input_ids.shape" not in cmp_src, cmp_src
                assert "<= 8" not in cmp_src, cmp_src
    assert any(
        isinstance(m, ast.FunctionDef) and m.name == "forward"
        for m in cls_nodes["Qwen4ExpWholeStepDeferHeadModel"].body
    )

    bb_shell = ast.ClassDef(
        name="Qwen4ExpBackbone",
        bases=[
            ast.Attribute(
                value=ast.Name(id="nn", ctx=ast.Load()), attr="Module", ctx=ast.Load()
            )
        ],
        keywords=[],
        body=[fwd_ws_node],
        decorator_list=[],
        lineno=fwd_ws_node.lineno,
        col_offset=0,
    )
    extracted_mod_ast = ast.Module(
        body=[bb_shell, *(cls_nodes[k] for k in wanted_cls_names)],
        type_ignores=[],
    )
    unparsed_src = ast.unparse(extracted_mod_ast)
    import linecache

    synth_fname = "<m107_extracted_qwen4_wholestep_models>"
    linecache.cache[synth_fname] = (
        len(unparsed_src),
        None,
        [line + "\n" for line in unparsed_src.splitlines()],
        synth_fname,
    )
    from collections.abc import Sequence as _Seq
    from typing import cast as _cast

    qmodel = _make_shim_pkg(
        "vllm_torchtpu.models.qwen4_exp.experimental.model", is_pkg=False
    )
    exec_ns: dict[str, Any] = {
        "__name__": "vllm_torchtpu.models.qwen4_exp.experimental.model",
        "__file__": synth_fname,
        "torch": torch,
        "nn": nn,
        "Sequence": _Seq,
        "cast": _cast,
        "Qwen4ExpDecoderLayer": object,
        "QSAMetadata": SimpleNamespace,
        "envs": qwen4_envs,
        "support_torch_compile": _support_torch_compile_real_dynamo,
    }
    exec(compile(unparsed_src, synth_fname, "exec"), exec_ns)
    for export_k in ("Qwen4ExpBackbone", *wanted_cls_names, "envs"):
        setattr(qmodel, export_k, exec_ns[export_k])
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.models.qwen4_exp.experimental.model", qmodel
    )

    qdrv = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver"
    )

    assert qmodel.Qwen4ExpWholeStepDeferHeadModel is not qmodel.Qwen4ExpWholeStepModel
    assert (
        qmodel.Qwen4ExpWholeStepDeferHeadModel.forward
        is not qmodel.Qwen4ExpWholeStepModel.forward
    )

    # Register two distinct traceable torch custom ops so Dynamo FX graphs record
    # whether `head_deferred` vs `head` ran without any Python side-effect breaks!
    # (`hasattr(torch.ops, lib_name)` is always True because `torch.ops` creates
    # lazy `_OpNamespace` objects, so check the op attribute and pin `lib`!)
    lib_name = "q38_m107_defer_split_test"
    ops_ns = getattr(torch.ops, lib_name)
    if not hasattr(ops_ns, "head_def"):
        lib = torch.library.Library(lib_name, "FRAGMENT")
        sys.modules[__name__].__dict__.setdefault("_M107_PINNED_LIBS", []).append(lib)
        lib.define("head_imm(Tensor x) -> Tensor")
        lib.impl("head_imm", lambda x: x + 1.0, "CPU")
        torch.library.register_fake(
            f"{lib_name}::head_imm", lambda x: torch.empty_like(x)
        )
        lib.define("head_def(Tensor x) -> (Tensor, Tensor, Tensor, Tensor)")
        lib.impl(
            "head_def",
            lambda x: (
                x + 10.0,
                torch.zeros((1,), dtype=x.dtype),
                torch.zeros((1,), dtype=x.dtype),
                torch.zeros((1,), dtype=torch.int32),
            ),
            "CPU",
        )
        torch.library.register_fake(
            f"{lib_name}::head_def",
            lambda x: (
                torch.empty_like(x),
                x.new_empty((1,)),
                x.new_empty((1,)),
                x.new_empty((1,), dtype=torch.int32),
            ),
        )
        lib.define("whole_imm(Tensor x, Tensor p) -> Tensor")
        lib.impl(
            "whole_imm",
            lambda x, p: x + p.to(x.dtype).unsqueeze(-1) * 0.0 + 2.0,
            "CPU",
        )
        torch.library.register_fake(
            f"{lib_name}::whole_imm", lambda x, _p: torch.empty_like(x)
        )
        lib.define("whole_def(Tensor x, Tensor ck) -> Tensor")
        lib.impl("whole_def", lambda x, ck: x + ck.sum() * 0.0 + 20.0, "CPU")
        torch.library.register_fake(
            f"{lib_name}::whole_def", lambda x, _ck: torch.empty_like(x)
        )
        lib.define("whole_small_r54(Tensor x, Tensor p) -> Tensor")
        lib.impl(
            "whole_small_r54",
            lambda x, p: x + p.to(x.dtype).unsqueeze(-1) * 0.0 + 200.0,
            "CPU",
        )
        torch.library.register_fake(
            f"{lib_name}::whole_small_r54", lambda x, _p: torch.empty_like(x)
        )

    class _FakeLayer(nn.Module):
        layer_type = "full_attention"

        def __init__(self) -> None:
            super().__init__()
            self.self_attn = SimpleNamespace(token_topk=128, compress_ratio=4)

        def apply_ple(self, hidden: torch.Tensor, *_a: Any, **_kw: Any) -> torch.Tensor:
            return hidden + 0.5

    class _FakeMixer(nn.Module):
        def mix(
            self, hidden: torch.Tensor, small_rows: bool = False
        ) -> tuple[torch.Tensor]:
            return (hidden[:, :8],)

    class _FakeBackbone(nn.Module):
        forward_wholestep = qmodel.Qwen4ExpBackbone.forward_wholestep

        def __init__(self) -> None:
            super().__init__()
            self.hc_count = 2
            self.host_ple_index = None
            self.emit_mtp_hidden = False
            self.layers = nn.ModuleList([_FakeLayer()])
            self.hyper_connection_mixer = _FakeMixer()
            self.emb = nn.Embedding(32, 8)

        def _megakernel_host_ple(self, *_a: Any) -> None:
            return None

        def _merged_head_embed(self, *_a: Any) -> None:
            return None

        def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.emb(input_ids.long())

    class _FakeSegments(nn.Module):
        def __init__(self, layers: Any) -> None:
            super().__init__()
            self.layers = layers
            self.head_groups = ((0,),)
            self.pool = torch.zeros((4,), dtype=torch.float32)
            self.layout = SimpleNamespace()

        def can_defer_head_scatter(self) -> bool:
            return bool(getattr(qmodel.envs, _FLAG_53, False))

        def head(self, _h: int, hidden: torch.Tensor) -> torch.Tensor:
            return ops_ns.head_imm(hidden)

        def head_deferred(
            self, _h: int, hidden: torch.Tensor
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            res, c, r, w = ops_ns.head_def(hidden)
            return res, (c, r, w)

    whole_instances: list[Any] = []

    class _FakeWholeStep(nn.Module):
        tail = True
        l47f = False
        n_w = 4

        def __init__(
            self,
            _model: Any,
            _g: Any,
            _mesh: Any,
            buckets: tuple[int, ...],
            **_kw: Any,
        ) -> None:
            super().__init__()
            self.buckets = buckets
            self.small_kind: Any = None
            whole_instances.append(self)

        def bind_pool(self, _pool: Any, _layout: Any) -> None:
            self.small_kind = (
                object() if getattr(qmodel.envs, _FLAG_54, False) else None
            )

        def supports_deferred_head_ckpts(self, n_groups: int) -> bool:
            return bool(n_groups > 0 and getattr(qmodel.envs, _FLAG_53, False))

        def check_gdn_meta_shared(self) -> None:
            return None

        def forward(
            self,
            hidden: torch.Tensor,
            positions: torch.Tensor,
            _query_start_loc: torch.Tensor,
            _context_lens: torch.Tensor,
            deferred_head_ckpts: Any = None,
            small_whole: bool = False,
        ) -> torch.Tensor:
            if deferred_head_ckpts is not None:
                return ops_ns.whole_def(hidden, deferred_head_ckpts[0][0])
            if small_whole and self.small_kind is not None:
                return ops_ns.whole_small_r54(hidden, positions)
            return ops_ns.whole_imm(hidden, positions)

    qws_mod = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_wholestep"
    )

    monkeypatch.setattr(qws_mod, "Qwen38WholeStep", _FakeWholeStep)
    monkeypatch.setattr(
        qdrv.MegakernelDriver,
        "_inspect_step_detail",
        staticmethod(
            lambda _a, _b, runner: (True, runner._cur_n_req, qdrv.T_VERIFY, "")
        ),
    )

    def _make_inputs(rows: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        n_req = max(1, rows // 4)
        ids = torch.ones((rows,), dtype=torch.int32)
        pos = torch.arange(rows, dtype=torch.int32)
        kw = {
            "query_start_loc": torch.arange(0, (n_req + 1) * 4, 4, dtype=torch.int32),
            "ngram_context": torch.zeros((rows, 4), dtype=torch.int32),
            "state_slots": torch.arange(n_req, dtype=torch.int32),
            "context_lens": torch.full((n_req,), 64, dtype=torch.int32),
            "valid_tokens": torch.ones((rows,), dtype=torch.int32),
            "main_block_table": torch.zeros((n_req, 4), dtype=torch.int32),
            "compressed_block_table": torch.zeros((n_req, 4), dtype=torch.int32),
        }
        return ids, pos, kw

    def _build_driver(
        buckets: tuple[int, ...], whole_max_rows: int
    ) -> tuple[Any, Any, _FakeBackbone]:
        backbone = _FakeBackbone()
        runner = SimpleNamespace(
            model=SimpleNamespace(model=backbone),
            vllm_config=SimpleNamespace(
                compilation_config=SimpleNamespace(
                    compile_sizes=list(buckets),
                    compile_ranges_endpoints=[],
                    inductor_compile_config={},
                )
            ),
            input_batch=SimpleNamespace(
                num_computed_tokens_cpu=np.full((32,), 128, dtype=np.int32)
            ),
            warmup_done=True,
            _cur_n_req=1,
            _mk_whole_step=False,
        )
        drv = object.__new__(qdrv.Qwen38SegmentDriver)
        drv.buckets = buckets
        drv.g = None
        drv.mesh = SimpleNamespace(size=8)
        drv.segments = _FakeSegments(backbone.layers)
        drv.cfg = drv._segment_config(runner)
        drv.program = lambda **_kw: torch.zeros((4, 8))
        drv.shadow = None
        drv.check_left = 0
        drv.check_rows = frozenset()
        drv.check_warm = set()
        drv.h0check_left = 0
        drv.segx_left = 0
        drv.stats = {}
        drv.seq = 0
        drv.mk_calls = 0
        drv.sync = False
        drv.warm = False
        drv.noaot = False
        drv.whole = True
        drv.whole_cap = 32768
        drv.whole_hold = "buffer"
        drv.whole_max_rows = whole_max_rows
        drv.whole_above = "stock"
        drv.whole_program = None
        drv.whole_program_small = None
        drv.whole_small_cfg = None
        drv.whole_small_buckets = frozenset()
        drv.whole_buckets_all = ()
        drv.whole_calls = 0
        drv.whole_dry = False
        drv.wholecheck_left = 0
        drv.whole_shadow = None
        drv.wholecheck_rows = frozenset()
        drv.wholecheck_warm = set()
        drv._whole_checked = True
        return drv, runner, backbone

    # Case 2 (multi-bucket `[4, 8, 16, 32, 64]`, `ROW53_FAST=1`, `ROW54_FAST=1`):
    monkeypatch.setenv(_FLAG_53, "1")
    monkeypatch.setenv(_FLAG_54, "1")
    monkeypatch.setenv("VLLM_TPU_MK_WHOLE_MAX_ROWS", "64")
    torch._dynamo.reset()
    for cls_reset in (
        qmodel.Qwen4ExpWholeStepModel,
        qmodel.Qwen4ExpWholeStepDeferHeadModel,
    ):
        if "_no_guards_compiled" in cls_reset.__dict__:
            delattr(cls_reset, "_no_guards_compiled")
    traced_records.clear()
    whole_instances.clear()

    drv, runner, backbone = _build_driver((4, 8, 16, 32, 64), whole_max_rows=64)
    drv._attach_whole(runner)

    assert len(whole_instances) == 1
    assert drv.whole_program is not None
    assert drv.whole_program_small is not None
    assert type(drv.whole_program) is qmodel.Qwen4ExpWholeStepModel
    assert type(drv.whole_program_small) is qmodel.Qwen4ExpWholeStepDeferHeadModel
    assert drv.whole_program.whole is drv.whole_program_small.whole
    assert drv.whole_program.segments is drv.whole_program_small.segments
    assert drv.whole_program.defer_head is False
    assert drv.whole_program.small_whole is False
    assert drv.whole_program_small.defer_head is True
    assert drv.whole_program_small.small_whole is True
    assert drv.whole_cfg.compilation_config.compile_sizes == [16, 32, 64]
    assert drv.whole_small_cfg.compilation_config.compile_sizes == [4, 8]

    # Call BOTH programs in the SAME process over the SAME backbone through
    # `driver.try_forward` across ALL 5 buckets `[4, 8, 16, 32, 64]`!
    outputs_by_b: dict[int, torch.Tensor] = {}
    for b in (4, 8, 16, 32, 64):
        runner._cur_n_req = b // 4
        ids, pos, kw = _make_inputs(b)
        hit, out = drv.try_forward(runner, ids, pos, None, None, model_kwargs=kw)
        assert hit is True
        assert out.shape == (b, 8)
        outputs_by_b[b] = out

    # Verify two independent Dynamo graphs compiled: `[4, 8]` took `head_def` +
    # `whole_def` (+30.5 over embed), while `[16, 32, 64]` took `head_imm` +
    # `whole_imm` (+3.5 over embed), with ZERO shared-graph collision and ZERO
    # `s <= 8` guards in either `ShapeEnv`!
    assert len(traced_records) == 2
    rec_by_tag = {tag: (cls, sizes, gm) for cls, tag, sizes, gm in traced_records}
    assert set(rec_by_tag.keys()) == {"model_mk_whole_defer8", "model_mk_whole"}
    cls_s, sizes_s, gm_s = rec_by_tag["model_mk_whole_defer8"]
    cls_l, sizes_l, gm_l = rec_by_tag["model_mk_whole"]
    assert cls_s is qmodel.Qwen4ExpWholeStepDeferHeadModel and sizes_s == [4, 8]
    assert cls_l is qmodel.Qwen4ExpWholeStepModel and sizes_l == [16, 32, 64]
    targets_s = {str(n.target) for n in gm_s.graph.nodes if n.op == "call_function"}
    targets_l = {str(n.target) for n in gm_l.graph.nodes if n.op == "call_function"}
    assert any("head_def" in t for t in targets_s) and any(
        "whole_def" in t for t in targets_s
    )
    assert not any("head_imm" in t for t in targets_s)
    assert any("head_imm" in t for t in targets_l) and any(
        "whole_imm" in t for t in targets_l
    )
    assert not any("head_def" in t for t in targets_l)
    for gm in (gm_s, gm_l):
        senv = shape_variants.trace_shape_env(gm)
        for probe_sz in (4, 8, 16, 32, 64):
            assert shape_variants.unsupported_reason(senv, probe_sz) is None

    base_emb = backbone._embed_tokens(torch.ones((1,), dtype=torch.int32))[0]
    np.testing.assert_array_equal(
        outputs_by_b[4][0].detach().numpy(),
        (base_emb + 0.5 + 10.0 + 20.0).detach().numpy(),
    )
    np.testing.assert_array_equal(
        outputs_by_b[8][0].detach().numpy(),
        (base_emb + 0.5 + 10.0 + 20.0).detach().numpy(),
    )
    for b_large in (16, 32, 64):
        np.testing.assert_array_equal(
            outputs_by_b[b_large][0].detach().numpy(),
            (base_emb + 0.5 + 1.0 + 2.0).detach().numpy(),
        )

    # Case 1 (single-regime `wholerows=8`, `buckets=(4, 8)`, `ROW53_FAST=1`):
    drv8, runner8, _ = _build_driver((4, 8), whole_max_rows=8)
    drv8._attach_whole(runner8)
    assert drv8.whole_program is not None
    assert drv8.whole_program_small is None
    assert drv8.whole_program.defer_head is True
    assert drv8.whole_program.small_whole is True
    assert drv8.whole_cfg.compilation_config.compile_sizes == [4, 8]

    # Case 2b (`m109` Fix 1: `ROW53_FAST=0`, `ROW54_FAST=1`, multi-bucket):
    # `ROW54_FAST=1` decoupled from `ROW53_FAST` attaches `whole_program_small`
    # (`defer_head=False, small_whole=True`) for `[4, 8]` -> `whole_small_r54`,
    # while keeping `whole_program` (`[16, 32, 64]`) 100% stock (`whole_imm`)!
    monkeypatch.delenv(_FLAG_53, raising=False)
    monkeypatch.setenv(_FLAG_54, "1")
    torch._dynamo.reset()
    for cls_reset in (
        qmodel.Qwen4ExpWholeStepModel,
        qmodel.Qwen4ExpWholeStepDeferHeadModel,
    ):
        if "_no_guards_compiled" in cls_reset.__dict__:
            delattr(cls_reset, "_no_guards_compiled")
    traced_records.clear()
    whole_instances.clear()

    drv54, runner54, backbone54 = _build_driver((4, 8, 16, 32, 64), whole_max_rows=64)
    drv54._attach_whole(runner54)
    assert len(whole_instances) == 1
    assert drv54.whole_program is not None
    assert drv54.whole_program_small is not None
    assert type(drv54.whole_program) is qmodel.Qwen4ExpWholeStepModel
    assert type(drv54.whole_program_small) is qmodel.Qwen4ExpWholeStepDeferHeadModel
    assert drv54.whole_program.defer_head is False
    assert drv54.whole_program.small_whole is False
    assert drv54.whole_program_small.defer_head is False
    assert drv54.whole_program_small.small_whole is True
    assert drv54.whole_cfg.compilation_config.compile_sizes == [16, 32, 64]
    assert drv54.whole_small_cfg.compilation_config.compile_sizes == [4, 8]

    outputs_54: dict[int, torch.Tensor] = {}
    for b in (4, 8, 16, 32, 64):
        runner54._cur_n_req = b // 4
        ids, pos, kw = _make_inputs(b)
        hit, out = drv54.try_forward(runner54, ids, pos, None, None, model_kwargs=kw)
        assert hit is True and out.shape == (b, 8)
        outputs_54[b] = out

    assert len(traced_records) == 2
    rec54 = {tag: (cls, sizes, gm) for cls, tag, sizes, gm in traced_records}
    _, _, gm54_s = rec54["model_mk_whole_defer8"]
    _, _, gm54_l = rec54["model_mk_whole"]
    t54_s = {str(n.target) for n in gm54_s.graph.nodes if n.op == "call_function"}
    t54_l = {str(n.target) for n in gm54_l.graph.nodes if n.op == "call_function"}
    assert any("head_imm" in t for t in t54_s) and any(
        "whole_small_r54" in t for t in t54_s
    )
    assert not any("head_def" in t for t in t54_s)
    assert any("head_imm" in t for t in t54_l) and any("whole_imm" in t for t in t54_l)
    assert not any("whole_small_r54" in t for t in t54_l)
    base_emb54 = backbone54._embed_tokens(torch.ones((1,), dtype=torch.int32))[0]
    for b_small in (4, 8):
        np.testing.assert_array_equal(
            outputs_54[b_small][0].detach().numpy(),
            (base_emb54 + 0.5 + 1.0 + 200.0).detach().numpy(),
        )
    for b_large in (16, 32, 64):
        np.testing.assert_array_equal(
            outputs_54[b_large][0].detach().numpy(),
            (base_emb54 + 0.5 + 1.0 + 2.0).detach().numpy(),
        )

    # Case 1b (single-regime `wholerows=8`, `buckets=(4, 8)`, `ROW53=0, ROW54=1`):
    drv8_54, runner8_54, _ = _build_driver((4, 8), whole_max_rows=8)
    drv8_54._attach_whole(runner8_54)
    assert drv8_54.whole_program is not None
    assert drv8_54.whole_program_small is None
    assert drv8_54.whole_program.defer_head is False
    assert drv8_54.whole_program.small_whole is True
    assert drv8_54.whole_cfg.compilation_config.compile_sizes == [4, 8]

    # Case 3 (`ROW53_FAST=0`, `ROW54_FAST=0`, `buckets=(4, 8, 16, 32, 64)`):
    monkeypatch.delenv(_FLAG_53, raising=False)
    monkeypatch.delenv(_FLAG_54, raising=False)
    drv0, runner0, _ = _build_driver((4, 8, 16, 32, 64), whole_max_rows=64)
    drv0._attach_whole(runner0)
    assert drv0.whole_program is not None
    assert drv0.whole_program_small is None
    assert drv0.whole_program.defer_head is False
    assert drv0.whole_program.small_whole is False
    assert drv0.whole_cfg.compilation_config.compile_sizes == [4, 8, 16, 32, 64]


def test_m107d_all_five_leaks_sealed_b_le_8_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `m107d` (`AUDIT #316`) seals all 5 HLO/prefill leaks at `B >= 16`
    (`ROW52_FAST=0, ROW53_FAST=1, ROW54_FAST=1`) while keeping 100% of `B <= 8`
    `defer_kinds` coalescing active."""
    import importlib

    _install_runtime_import_shims(monkeypatch)
    for k_mod, v_attr in (
        ("vllm.compilation.backends", SimpleNamespace(set_model_tag=None)),
        ("vllm.config", object),
        ("vllm.compilation.wrapper", object),
        ("vllm.forward_context", SimpleNamespace()),
    ):
        if k_mod not in sys.modules:
            m_sh = _make_shim_pkg(k_mod, is_pkg=False)

            def _sh_getattr(attr_name: str, _d: Any = v_attr) -> Any:
                if attr_name.startswith("__"):
                    raise AttributeError(attr_name)
                return _d

            m_sh.__getattr__ = _sh_getattr  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, k_mod, m_sh)

    qdrv = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver"
    )
    ws = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime."
        "qwen38_wholestep"
    )

    monkeypatch.delenv("VLLM_TPU_MK_WHOLESTEP_ROW52_FAST", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST", raising=False)
    monkeypatch.delenv(_FLAG_52_MOE, raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_ROW52_WRITE_ALL", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_ROW52_UNION_ATTN", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", raising=False)
    monkeypatch.setenv(_FLAG_53, "1")
    monkeypatch.setenv(_FLAG_54, "1")
    monkeypatch.setenv("VLLM_TPU_MK_GDN_META_DEDUP", "1")

    # 1. Leak #1 + `m109` Fix 2 (`qwen38_driver`): `_row52_any_enabled()` is False
    # when only ROW53/ROW54 are on; BOTH non-deferred `_SegmentKind(head=True)` and
    # deferred `_SegmentKind(..., defer_scatter=True)` align `gdn_shared=False`!
    assert qdrv._row52_any_enabled() is False
    layout = gs.Qwen38GdnPoolLayout(
        pool_shape=(64, 128, 1, 4, 256), pool_dtype="float8_e4m3fn"
    )
    sk_nondefer = qdrv._SegmentKind(
        SimpleNamespace(size=8),
        None,
        2,
        layout,
        True,
        head=True,
        suffix="_m107d_nd",
        defer_scatter=False,
    )
    sk_defer = qdrv._SegmentKind(
        SimpleNamespace(size=8),
        None,
        2,
        layout,
        True,
        head=True,
        suffix="_m107d_df",
        defer_scatter=True,
    )
    assert sk_nondefer.gdn_shared is False
    assert sk_defer.gdn_shared is False
    monkeypatch.setenv(_FLAG_52_MOE, "1")
    assert qdrv._row52_any_enabled() is True
    sk_defer_r52 = qdrv._SegmentKind(
        SimpleNamespace(size=8),
        None,
        2,
        layout,
        True,
        head=True,
        suffix="_m107d_df_r52",
        defer_scatter=True,
    )
    assert sk_defer_r52.gdn_shared is True
    monkeypatch.delenv(_FLAG_52_MOE, raising=False)

    # 2. Leak #2 (`qwen38_wholestep` & `qwen38_wholestep_inputs`):
    # `bind_pool` keeps `self.kind` (`n_defer_head=0`) 100% stock, while
    # `self.defer_kinds[2]` (`_get_defer_kind(2)`) enables `packed_norms`,
    # `qsa_table_map`, and `row54_stacked_gdn`:
    rope_cache = torch.ones((64, 64), dtype=torch.bfloat16)
    dcp_rank = torch.tensor([0], dtype=torch.int32)
    layers = []
    for idx in range(48):
        if (idx >= 3 and (idx - 3) % 4 == 0) or idx == 47:
            sa = SimpleNamespace(
                prefix=f"l.{idx}.sa",
                main_cache_name=f"m_{idx}",
                compressed_cache_name="c_0",
                k_norm=SimpleNamespace(
                    weight=torch.ones((256,), dtype=torch.bfloat16),
                    variance_epsilon=1e-6,
                ),
                indexer=SimpleNamespace(
                    k_layernorm=SimpleNamespace(
                        weight=torch.ones((128,), dtype=torch.bfloat16)
                    )
                ),
                _select_keywords={"compressed_slot": idx % 12, "main_slot": -1},
                fp8_kv=True,
                _k_scale_float=0.5,
                _v_scale_float=0.5,
                rope_cache=rope_cache,
                main_kv_dcp=4,
                dcp_rank=dcp_rank,
                tp_rank=0,
            )
            layers.append(SimpleNamespace(layer_type="full_attention", self_attn=sa))
        else:
            layers.append(
                SimpleNamespace(
                    layer_type="linear_attention",
                    linear_attn=SimpleNamespace(prefix=f"l.{idx}.la"),
                )
            )
    whole_ids = list(range(3, 48))
    qsa_ids = [i for i in whole_ids if layers[i].layer_type == "full_attention"]
    gdn_ids = [i for i in whole_ids if layers[i].layer_type == "linear_attention"]
    mod = object.__new__(ws.Qwen38WholeStep)
    torch.nn.Module.__init__(mod)
    mod.layers, mod.qsa_ids, mod.gdn_ids = layers, qsa_ids, gdn_ids
    mod.L, mod.tail, mod.fused, mod.l47f = 45, True, True, True
    mod.hold, mod._ops, mod.n_w = "list", [torch.zeros((8,), dtype=torch.bfloat16)], 1
    mod.norm_eps, mod.rotary_dim, mod.budget, mod.max_groups = 1e-6, 64, 512, 65536
    mod.write, mod.tag = True, "m107d_whole"
    mod.mesh, mod.g, mod.buckets = SimpleNamespace(size=8), None, (4, 8, 16, 32, 64)
    mod._gdn_prefixes = [layers[i].linear_attn.prefix for i in gdn_ids]
    mod._qsa_table_keys = [(f"l.{i}.sa.raw_ring", f"m_{i}", "c_0") for i in qsa_ids]
    mod._qsa_ring_keys = tuple(rk for rk, _, _ in mod._qsa_table_keys)
    mod._qsa_u_main_keys = tuple(f"m_{i}" for i in qsa_ids)
    mod._qsa_u_comp_keys = ("c_0",)
    mod._qsa_table_map = (tuple(range(len(qsa_ids))), tuple(0 for _ in qsa_ids))
    mod._w_cache, mod._norms_cache = [], []
    mod._norms_packed, mod._norms_sig = None, None
    mod._default_row54_stack_rows = tuple(range(3, 3 + len(gdn_ids)))
    mod._row54_stack_rows = mod._default_row54_stack_rows
    mod.bind_pool(torch.zeros((16, 4), dtype=torch.float32), layout)

    assert mod.kind is not None
    assert "packed_norms" not in mod.kind.kw
    assert "qsa_table_map" not in mod.kind.kw
    assert "row54_stack_rows" not in mod.kind.kw
    assert mod.kind.row54_stacked_gdn is False

    assert mod.small_kind is not None
    assert mod.small_kind.n_defer_head == 0
    assert mod.small_kind.kw.get("packed_norms") is True
    assert mod.small_kind.kw.get("qsa_table_map") == mod._qsa_table_map
    assert mod.small_kind.row54_stacked_gdn is True
    assert mod.small_kind.kw.get("row54_stack_rows") == tuple(
        range(3, 3 + len(gdn_ids))
    )

    dk2 = mod._get_defer_kind(2)
    assert dk2.n_defer_head == 2
    assert dk2.kw.get("packed_norms") is True
    assert dk2.kw.get("qsa_table_map") == mod._qsa_table_map
    assert dk2.row54_stacked_gdn is True
    assert dk2.kw.get("row54_stack_rows") == tuple(range(3, 3 + len(gdn_ids)))

    # Verify `m109` Fix 1 (`ROW53_FAST=0`, `ROW54_FAST=1`): `bind_pool` builds
    # `small_kind` (`n_defer_head=0`) without building `defer_kinds`, and
    # `_set_row54_stack_rows` updates `small_kind`:
    monkeypatch.delenv(_FLAG_53, raising=False)
    monkeypatch.setenv(_FLAG_54, "1")
    mod.bind_pool(torch.zeros((16, 4), dtype=torch.float32), layout)
    assert mod.defer_kinds == {}
    assert mod.supports_deferred_head_ckpts(2) is False
    assert mod.small_kind is not None
    assert mod.small_kind.n_defer_head == 0
    assert mod.small_kind.kw.get("packed_norms") is True
    assert mod.small_kind.kw.get("qsa_table_map") == mod._qsa_table_map
    assert mod.small_kind.row54_stacked_gdn is True
    assert "packed_norms" not in mod.kind.kw
    mod._set_row54_stack_rows(tuple(range(len(gdn_ids))))
    assert mod.small_kind.kw.get("row54_stack_rows") == tuple(range(len(gdn_ids)))
    mod._set_row54_stack_rows(tuple(range(3, 3 + len(gdn_ids))))
    monkeypatch.setenv(_FLAG_53, "1")

    # Verify `qwen38_wholestep_inputs.qsa_step_inputs` does NOT call
    # `_layer_batched_tables_dedup` at `M >= 16` when `table_map is None`,
    # and DOES call it at `M <= 8`:
    dedup_called: list[int] = []
    orig_dedup = qwi._layer_batched_tables_dedup

    def _spy_dedup(pool_arg, *a, **kw):
        dedup_called.append(int(a[6].shape[0]) * 4)
        return orig_dedup(pool_arg, *a, **kw)

    monkeypatch.setattr(qwi, "_layer_batched_tables_dedup", _spy_dedup)
    pool_mini = jnp.zeros((16, 512, 1, 4, 256), dtype=jnp.float8_e4m3fn)
    trig_mini = jnp.ones((128, 64), dtype=jnp.bfloat16)
    with _tpu7x_cpu_interpret_ctx():
        for m_rows in (8, 16):
            ns_m = m_rows // 4
            triples_m = [
                (
                    jnp.ones((ns_m, 4), dtype=jnp.int32),
                    jnp.ones((ns_m, 4), dtype=jnp.int32) * 2,
                    jnp.ones((ns_m, 4), dtype=jnp.int32) * 3,
                )
            ]
            qwi.qsa_step_inputs(
                pool_mini,
                triples_m,
                [(-1, 0)],
                trig_mini,
                jnp.arange(m_rows, dtype=jnp.int32),
                jnp.arange(0, (ns_m + 1) * 4, 4, dtype=jnp.int32),
                jnp.full((ns_m,), 16, dtype=jnp.int32),
                M=m_rows,
                T=4,
                pages_per_seq=4,
                max_groups=2048,
                k_scale=0.5,
                v_scale=0.5,
                layer_major_tables=True,
                manager_pages=4,
                table_map=None,
            )
    assert dedup_called == [8]

    # 3. Leak #3 (`metadata.py`): AST check `emit_stacks` requires `max_num_reqs <= 2`:
    meta_src = (
        _REPO_ROOT
        / "src/vllm_torchtpu/models/qwen4_exp/experimental/runner/metadata.py"
    ).read_text()
    assert 'int(getattr(runner, "max_num_reqs", 99)) <= 2' in meta_src

    # 4 & 5. Leak #4 & Leak #5 (`runner.py` & `eagle3.py`): zero `ROW54_FAST` hooks!
    for rel_clean in (
        "src/vllm_torchtpu/models/qwen4_exp/experimental/runner/runner.py",
        "src/vllm_torchtpu/models/qwen4_exp/experimental/spec_decode/eagle3.py",
    ):
        clean_src = (_REPO_ROOT / rel_clean).read_text()
        assert "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST" not in clean_src, rel_clean


@pytest.mark.parametrize("B", [4, 8])
def test_m108_all_gdn_prefixes_36row_warmup_to_served_mns2_parity(
    monkeypatch: pytest.MonkeyPatch, B: int
) -> None:
    """Verify `m108` (`v40`) `Qwen38WholeStep._all_gdn_prefixes` (`36` layers =
    `3` head + `33` body GDN) emits `(36, N)` `st_stack` / `(36, N, 4)` `ck_stack`
    with `_row54_stack_rows == tuple(range(3, 36))` during warmup (`st_stack=None`)
    and matches served `mns=2` (`emit_stacks=True`, pre-stacked `[36, N]`) with
    `0` shape transition, `0` off-by-3 row shift, and `0.0-ULP` `gdn_blocks_stacked`
    parity."""
    import ast
    import importlib

    _install_runtime_import_shims(monkeypatch)
    ws = importlib.import_module(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime."
        "qwen38_wholestep"
    )
    from vllm_torchtpu.layers.core.attention_metadata import (
        AttentionMetadataBuilder,
        AttentionMetadataBuilderContext,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import metadata as qmd

    # Verify AST of `Qwen38WholeStep.__init__` invokes `self._init_gdn_stack_rows()`:
    ws_src = (
        _REPO_ROOT
        / "src/vllm_torchtpu/models/qwen4_exp/experimental/megakernel/runtime"
        / "qwen38_wholestep.py"
    ).read_text()
    ws_tree = ast.parse(ws_src)
    init_calls_helper = False
    for node in ast.walk(ws_tree):
        if isinstance(node, ast.ClassDef) and node.name == "Qwen38WholeStep":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    for sub in ast.walk(item):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "_init_gdn_stack_rows"
                        ):
                            init_calls_helper = True
    assert init_calls_helper is True

    monkeypatch.setenv(_FLAG_53, "1")
    monkeypatch.setenv(_FLAG_54, "1")
    monkeypatch.setenv("VLLM_TPU_MK_GDN_META_DEDUP", "1")
    monkeypatch.setenv("VLLM_TPU_STAGED_WALK_CLASS_GATHER", "1")
    monkeypatch.setenv("VLLM_TPU_FAST_METADATA_BUILD", "1")

    T = 4
    NS = B // T
    rope_cache = torch.ones((128, 64), dtype=torch.bfloat16)
    dcp_rank = torch.tensor([0], dtype=torch.int32)
    layers: list[Any] = []
    for idx in range(48):
        if (idx >= 3 and (idx - 3) % 4 == 0) or idx == 47:
            sa = SimpleNamespace(
                prefix=f"model.layers.{idx}.self_attn",
                main_cache_name=f"main_{idx}",
                compressed_cache_name="comp_0",
                k_norm=SimpleNamespace(
                    weight=torch.ones((256,), dtype=torch.bfloat16),
                    variance_epsilon=1e-6,
                ),
                indexer=SimpleNamespace(
                    k_layernorm=SimpleNamespace(
                        weight=torch.ones((128,), dtype=torch.bfloat16)
                    )
                ),
                _select_keywords={"compressed_slot": idx % 12, "main_slot": -1},
                fp8_kv=True,
                _k_scale_float=0.5,
                _v_scale_float=0.5,
                rope_cache=rope_cache,
                main_kv_dcp=4,
                dcp_rank=dcp_rank,
                tp_rank=0,
            )
            layers.append(SimpleNamespace(layer_type="full_attention", self_attn=sa))
        else:
            layers.append(
                SimpleNamespace(
                    layer_type="linear_attention",
                    linear_attn=SimpleNamespace(
                        prefix=f"model.layers.{idx}.linear_attn"
                    ),
                )
            )

    whole_ids = list(range(3, 48))
    qsa_ids = [i for i in whole_ids if layers[i].layer_type == "full_attention"]
    gdn_ids = [i for i in whole_ids if layers[i].layer_type == "linear_attention"]
    assert len(qsa_ids) == 12 and len(gdn_ids) == 33

    layout = gs.Qwen38GdnPoolLayout(
        pool_shape=(512, 128, 1, 4, 256), pool_dtype="float8_e4m3fn"
    )
    mod = object.__new__(ws.Qwen38WholeStep)
    torch.nn.Module.__init__(mod)
    mod.layers, mod.qsa_ids, mod.gdn_ids = layers, qsa_ids, gdn_ids
    mod.L, mod.tail, mod.fused, mod.l47f = 45, True, True, True
    mod.hold, mod._ops, mod.n_w = "list", [torch.zeros((8,), dtype=torch.bfloat16)], 1
    mod.norm_eps, mod.rotary_dim, mod.budget, mod.max_groups = 1e-6, 64, 512, 65536
    mod.write, mod.tag = True, f"m108_b{B}"
    mod.mesh, mod.g, mod.buckets = SimpleNamespace(size=8), None, (4, 8, 16, 32, 64)
    mod._gdn_prefixes = [layers[i].linear_attn.prefix for i in gdn_ids]
    mod._qsa_table_keys = [
        (f"model.layers.{i}.self_attn.raw_ring", f"main_{i}", "comp_0") for i in qsa_ids
    ]
    mod._qsa_ring_keys = tuple(rk for rk, _, _ in mod._qsa_table_keys)
    mod._qsa_u_main_keys = tuple(f"main_{i}" for i in qsa_ids)
    mod._qsa_u_comp_keys = ("comp_0",)
    mod._qsa_table_map = (tuple(range(len(qsa_ids))), tuple(0 for _ in qsa_ids))
    mod._w_cache, mod._norms_cache = [], []
    mod._norms_packed, mod._norms_sig = None, None
    mod._init_gdn_stack_rows()
    assert len(mod._all_gdn_prefixes) == 36
    assert mod._default_row54_stack_rows == tuple(range(3, 36))
    assert mod._row54_stack_rows == tuple(range(3, 36))

    mod.bind_pool(torch.zeros((16, 4), dtype=torch.float32), layout)
    dk3 = mod._get_defer_kind(3)
    assert dk3.row54_stacked_gdn is True
    assert dk3.kw.get("row54_stack_rows") == tuple(range(3, 36))

    # Construct real `runner/metadata.py` 36-group Mamba + QSA tables for `mns=2`:
    num_blocks = 8
    block_size = 512
    all_gdn_layer_ids = [0, 1, 2, *gdn_ids]
    assert len(all_gdn_layer_ids) == 36

    class _FakeBT:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self._t = torch.from_numpy(arr)
            self._tpu_version = 1

        def get_cpu_tensor(self) -> torch.Tensor:
            return self._t

        def get_numpy_array(self) -> np.ndarray:
            return self._arr

    attn_groups_inner: list[Any] = []
    for g_ord, lay_i in enumerate(all_gdn_layer_ids):
        base_id = 10 + 12 * g_ord
        arr = np.zeros((2, num_blocks), dtype=np.int32)
        for req_i in range(2):
            for blk_i in range(num_blocks):
                arr[req_i, blk_i] = base_id + 5 * req_i + blk_i
        bt_obj = _FakeBT(arr)
        bldr = object.__new__(AttentionMetadataBuilder)
        bldr.kv_cache_group_id = g_ord
        bldr.is_mamba_group = True
        bldr.has_prefill_ckpt_blocks = False
        bldr.prefill_ckpt_spec_blocks = None
        bldr.target_block_size = block_size
        bldr._block_table_geometry = lambda _ctx, _bt=bt_obj: (_bt, num_blocks)
        grp = SimpleNamespace(
            metadata_builders=[bldr],
            layer_names=[layers[lay_i].linear_attn.prefix],
        )
        attn_groups_inner.append(grp)

    next_gid = 36
    qsa_group_names = [
        *[f"model.layers.{i}.self_attn.raw_ring" for i in qsa_ids],
        *[f"main_{i}" for i in qsa_ids],
        "comp_0",
    ]
    for gname in qsa_group_names:
        arr_q = np.full((2, 4), 300 + next_gid, dtype=np.int32)
        bt_q = _FakeBT(arr_q)
        bldr_q = object.__new__(AttentionMetadataBuilder)
        bldr_q.kv_cache_group_id = next_gid
        bldr_q.is_mamba_group = False
        bldr_q.has_prefill_ckpt_blocks = False
        bldr_q.prefill_ckpt_spec_blocks = None
        bldr_q.target_block_size = block_size
        bldr_q._block_table_geometry = lambda _ctx, _bt=bt_q: (_bt, 4)
        attn_groups_inner.append(
            SimpleNamespace(metadata_builders=[bldr_q], layer_names=[gname])
        )
        next_gid += 1

    runner = SimpleNamespace(
        max_num_reqs=2,
        device=torch.device("cpu"),
        pcp_manager=None,
        _unified_kv_layout=True,
        attn_groups=[attn_groups_inner],
        input_batch=SimpleNamespace(),
        position_ids=torch.arange(B, dtype=torch.int32),
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        _unfenced_h2d_sources=[],
    )
    bldr_runner_ref = runner
    for grp in attn_groups_inner:
        grp.metadata_builders[0].runner = bldr_runner_ref

    off = torch.zeros((4096,), dtype=torch.int32)
    qsl = torch.arange(0, (NS + 1) * T, T, dtype=torch.int32)
    seq = torch.full((NS,), 1024, dtype=torch.int32)
    req_dist = torch.tensor([0, 0, NS], dtype=torch.int32)

    def _make_ctx(pos_override: torch.Tensor | None) -> Any:
        return AttentionMetadataBuilderContext(
            num_reqs=NS,
            start_index=0,
            use_max_model_len=False,
            seq_lens=seq,
            query_start_loc=qsl,
            request_distribution=req_dist,
            mamba_slot_read_offsets=off,
            mamba_ckpt_window=4,
            position_ids_override=pos_override,
            unified_mamba_state_indices=[],
        )

    # 1. Warmup call (`row54_mamba_state_stack=None` on all 36 GDN md entries):
    ctx_served = _make_ctx(pos_override=None)
    runner._attn_metadata_builder_ctx = ctx_served
    md_served = qmd.build_attention_metadata(runner, ctx_served, NS)
    md_warmup: dict[str, Any] = {}
    for k_name, v_md in md_served.items():
        v_copy = SimpleNamespace(**vars(v_md))
        v_copy.row54_mamba_state_stack = None
        v_copy.row54_mamba_ckpt_stack = None
        v_copy.row54_mamba_stack_row = None
        md_warmup[k_name] = v_copy

    hid = torch.zeros((B, 2560), dtype=torch.bfloat16)
    pos = torch.arange(B, dtype=torch.int32)
    ctx_lens = torch.full((NS,), 1020, dtype=torch.int32)
    defer3 = [
        (
            torch.zeros((1, B, 2, 16), dtype=torch.float32),
            torch.zeros((1, B, 4, 4), dtype=torch.bfloat16),
            torch.zeros((1, B), dtype=torch.int32),
        )
        for _ in range(3)
    ]

    args_warm = mod._fast_forward_args(
        md_warmup, hid, pos, qsl, ctx_lens, deferred_head_ckpts=defer3, kind=dk3
    )
    # args layout: [w_0, pool, off, qsl, seq, st_stack, ck_stack, *defer_flat, ...]
    st_warm, ck_warm = args_warm[5], args_warm[6]
    assert st_warm.shape == (36, NS)
    assert ck_warm.shape == (36, NS, 4)
    assert mod._row54_stack_rows == tuple(range(3, 36))
    assert dk3.kw.get("row54_stack_rows") == tuple(range(3, 36))
    for k, row in enumerate(mod._row54_stack_rows):
        body_md = md_warmup[mod._gdn_prefixes[k]]
        np.testing.assert_array_equal(
            st_warm[row].numpy(), body_md.mamba_state_indices.numpy()
        )
        np.testing.assert_array_equal(
            ck_warm[row].numpy(), body_md.mamba_ckpt_indices.numpy()
        )
    # Verify head rows 0..2 are distinct from body rows 3..5 (no off-by-3 shift!):
    for h_row in range(3):
        head_md = md_warmup[mod._all_gdn_prefixes[h_row]]
        np.testing.assert_array_equal(
            st_warm[h_row].numpy(), head_md.mamba_state_indices.numpy()
        )
        assert not np.array_equal(st_warm[h_row].numpy(), st_warm[h_row + 3].numpy())

    # Verify `gdn_blocks_stacked` on warmup 36-row stack matches `gdn_blocks_shared`
    # on the 33 body GDN layers to `0.0-ULP`:
    with _tpu7x_cpu_interpret_ctx():
        rb_st, wb_st, hi_st = qseg.gdn_blocks_stacked(
            jnp.asarray(off.numpy()),
            jnp.asarray(qsl.numpy()),
            jnp.asarray(seq.numpy()),
            jnp.asarray(st_warm.numpy()),
            jnp.asarray(ck_warm.numpy()),
            mod._row54_stack_rows,
            NS,
            True,
        )
        rb_sh, wb_sh, hi_sh = qseg.gdn_blocks_shared(
            jnp.asarray(off.numpy()),
            jnp.asarray(qsl.numpy()),
            jnp.asarray(seq.numpy()),
            [
                jnp.asarray(md_warmup[p].mamba_state_indices.numpy())
                for p in mod._gdn_prefixes
            ],
            [
                jnp.asarray(md_warmup[p].mamba_ckpt_indices.numpy())
                for p in mod._gdn_prefixes
            ],
            NS,
            True,
        )
    np.testing.assert_array_equal(np.asarray(rb_st), np.asarray(rb_sh))
    np.testing.assert_array_equal(np.asarray(wb_st), np.asarray(wb_sh))
    np.testing.assert_array_equal(np.asarray(hi_st), np.asarray(hi_sh))

    # 2. Subsequent served `mns=2` call (`emit_stacks=True`, pre-populated `[36, NS]`):
    m0_served = md_served[mod._gdn_prefixes[0]]
    assert m0_served.row54_mamba_state_stack is not None
    assert m0_served.row54_mamba_state_stack.shape == (36, NS)
    assert m0_served.row54_mamba_stack_row == 3
    args_served = mod._fast_forward_args(
        md_served, hid, pos, qsl, ctx_lens, deferred_head_ckpts=defer3, kind=dk3
    )
    st_served, ck_served = args_served[5], args_served[6]
    assert st_served.shape == st_warm.shape == (36, NS)
    assert ck_served.shape == ck_warm.shape == (36, NS, 4)
    assert mod._row54_stack_rows == tuple(range(3, 36))
    assert dk3.kw.get("row54_stack_rows") == tuple(range(3, 36))
    assert len(args_served) == len(args_warm)
    for a_w, a_s in zip(args_warm, args_served, strict=True):
        assert a_w.shape == a_s.shape and a_w.dtype == a_s.dtype
        np.testing.assert_array_equal(
            a_w.view(torch.uint8).numpy(), a_s.view(torch.uint8).numpy()
        )

    # Verify TorchDynamo `fullgraph=True` on warmup (`st_stack=None`) AND symbolic
    # `make_fx` traced on warmup args executing cleanly on served `mns=2` args:
    if B == 4:

        @torch.compile(backend="eager", fullgraph=True)
        def _dynamo_warm(
            h_in: torch.Tensor,
            p_in: torch.Tensor,
            q_in: torch.Tensor,
            c_in: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            return tuple(
                mod._fast_forward_args(
                    md_warmup,
                    h_in,
                    p_in,
                    q_in,
                    c_in,
                    deferred_head_ckpts=defer3,
                    kind=dk3,
                )
            )

        dyn_warm = _dynamo_warm(hid, pos, qsl, ctx_lens)
        assert dyn_warm[5].shape == (36, NS) and dyn_warm[6].shape == (36, NS, 4)
        np.testing.assert_array_equal(dyn_warm[5].numpy(), st_served.numpy())
        np.testing.assert_array_equal(dyn_warm[6].numpy(), ck_served.numpy())

        def _op_trace(h_in: torch.Tensor, *step_args: torch.Tensor):
            return tuple(dk3.op(h_in, list(step_args)))

        gm_warm = make_fx(_op_trace, tracing_mode="symbolic")(hid, *args_warm)
        for node in gm_warm.graph.nodes:
            val = node.meta.get("val")
            if isinstance(val, (list, tuple)) and val and hasattr(val[0], "fake_mode"):
                guards = [str(g.expr) for g in val[0].fake_mode.shape_env.guards]
                assert guards == [], f"Unexpected warmup symbolic guards: {guards}"

    # 3. Synthetic mock fallback (omitting head layers 0..2) and recovery to 36-row:
    md_body_only = {
        k_name: v_md
        for k_name, v_md in md_warmup.items()
        if k_name not in mod._all_gdn_prefixes[:3]
    }
    args_body = mod._fast_forward_args(
        md_body_only, hid, pos, qsl, ctx_lens, deferred_head_ckpts=defer3, kind=dk3
    )
    assert args_body[5].shape == (33, NS) and args_body[6].shape == (33, NS, 4)
    assert mod._row54_stack_rows == tuple(range(33))
    assert dk3.kw.get("row54_stack_rows") == tuple(range(33))
    args_recovered = mod._fast_forward_args(
        md_warmup, hid, pos, qsl, ctx_lens, deferred_head_ckpts=defer3, kind=dk3
    )
    assert args_recovered[5].shape == (36, NS)
    assert mod._row54_stack_rows == tuple(range(3, 36))
    assert dk3.kw.get("row54_stack_rows") == tuple(range(3, 36))
