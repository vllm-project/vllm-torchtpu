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
"""Integration & invariant test suite for unified super_sota_fp8_v1_ro."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]


def _has_real_pkg(name: str) -> bool:
    existing = sys.modules.get(name)
    if existing is not None:
        return getattr(existing, "__file__", None) is not None
    return importlib.util.find_spec(name) is not None


@pytest.fixture(autouse=True)
def _cpu_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    def _mod(name: str, is_pkg: bool = False) -> types.ModuleType:
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_pkg)
        if is_pkg:
            m.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, m)
        return m

    if not _has_real_pkg("vllm"):
        vllm_mod = _mod("vllm", is_pkg=True)
        vllm_log = _mod("vllm.logger")

        def _init_logger(name: str):
            lg = logging.getLogger(name)
            lg.info_once = lg.info  # type: ignore[attr-defined]
            lg.warning_once = lg.warning  # type: ignore[attr-defined]
            return lg

        vllm_log.init_logger = _init_logger  # type: ignore[attr-defined]
        vllm_mod.logger = vllm_log  # type: ignore[attr-defined]

        venvs = _mod("vllm.envs")
        venvs.VLLM_KV_CACHE_LAYOUT = "HND"  # type: ignore[attr-defined]
        venvs.VLLM_DISABLE_COMPILE_CACHE = False  # type: ignore[attr-defined]
        vllm_mod.envs = venvs  # type: ignore[attr-defined]

        vdist = _mod("vllm.distributed", is_pkg=True)
        vdist.tensor_model_parallel_all_gather = lambda x, *a, **k: x  # type: ignore[attr-defined]
        vdist.get_dp_group = lambda: None  # type: ignore[attr-defined]
        vdist.get_tp_group = lambda: None  # type: ignore[attr-defined]
        vdist.get_pcp_group = lambda: None  # type: ignore[attr-defined]
        vps = _mod("vllm.distributed.parallel_state")
        vps.get_dp_group = lambda: None  # type: ignore[attr-defined]
        vps.get_tp_group = lambda: None  # type: ignore[attr-defined]
        vdist.parallel_state = vps  # type: ignore[attr-defined]
        vllm_mod.distributed = vdist  # type: ignore[attr-defined]

        vcfg = _mod("vllm.config", is_pkg=True)
        vcfg.VllmConfig = object  # type: ignore[attr-defined]
        vcfgu = _mod("vllm.config.utils")
        vcfgu.CompileFactors = dict  # type: ignore[attr-defined]
        vcfgu.Range = object  # type: ignore[attr-defined]
        vcfgu.hash_config = lambda *a, **k: "0"  # type: ignore[attr-defined]
        vcfg.utils = vcfgu  # type: ignore[attr-defined]
        vllm_mod.config = vcfg  # type: ignore[attr-defined]

        vcomp = _mod("vllm.compilation", is_pkg=True)
        vcompi = _mod("vllm.compilation.compiler_interface")
        vcompi.CompilerInterface = object  # type: ignore[attr-defined]
        vcompw = _mod("vllm.compilation.wrapper")
        vcompw.TorchCompileWithNoGuardsWrapper = object  # type: ignore[attr-defined]
        vcompb = _mod("vllm.compilation.backends")
        vcompb.set_model_tag = lambda *a, **k: None  # type: ignore[attr-defined]
        vcomp.compiler_interface = vcompi  # type: ignore[attr-defined]
        vcomp.wrapper = vcompw  # type: ignore[attr-defined]
        vcomp.backends = vcompb  # type: ignore[attr-defined]
        vllm_mod.compilation = vcomp  # type: ignore[attr-defined]

        vutils = _mod("vllm.utils", is_pkg=True)
        vmath = _mod("vllm.utils.math_utils")
        vmath.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]
        vnet = _mod("vllm.utils.network_utils")
        vnet.get_ip = lambda: "127.0.0.1"  # type: ignore[attr-defined]
        vutils.math_utils = vmath  # type: ignore[attr-defined]
        vutils.network_utils = vnet  # type: ignore[attr-defined]
        vllm_mod.utils = vutils  # type: ignore[attr-defined]

        vv1 = _mod("vllm.v1", is_pkg=True)
        vv1s = _mod("vllm.v1.sample", is_pkg=True)
        vv1sm = _mod("vllm.v1.sample.metadata")
        vv1sm.SamplingMetadata = object  # type: ignore[attr-defined]
        vv1so = _mod("vllm.v1.sample.ops", is_pkg=True)
        vv1tk = _mod("vllm.v1.sample.ops.topk_topp_sampler")
        vv1tk.apply_top_k_top_p = lambda logits, k, p: logits  # type: ignore[attr-defined]
        vv1smpl = _mod("vllm.v1.sample.sampler")
        vv1smpl.Sampler = object  # type: ignore[attr-defined]
        vv1o = _mod("vllm.v1.outputs")
        vv1o.SamplerOutput = object  # type: ignore[attr-defined]
        vv1s.metadata = vv1sm  # type: ignore[attr-defined]
        vv1s.ops = vv1so  # type: ignore[attr-defined]
        vv1s.sampler = vv1smpl  # type: ignore[attr-defined]
        vv1c = _mod("vllm.v1.core", is_pkg=True)
        vv1cs = _mod("vllm.v1.core.sched", is_pkg=True)
        vv1cso = _mod("vllm.v1.core.sched.output")
        vv1cso.SchedulerOutput = object  # type: ignore[attr-defined]
        vv1cs.output = vv1cso  # type: ignore[attr-defined]
        vv1c.sched = vv1cs  # type: ignore[attr-defined]
        vv1.core = vv1c  # type: ignore[attr-defined]
        vv1.sample = vv1s  # type: ignore[attr-defined]
        vv1.outputs = vv1o  # type: ignore[attr-defined]
        vllm_mod.v1 = vv1  # type: ignore[attr-defined]

        vme = _mod("vllm.model_executor", is_pkg=True)
        vmel = _mod("vllm.model_executor.layers", is_pkg=True)
        vmer = _mod("vllm.model_executor.layers.rotary_embedding", is_pkg=True)
        vmerb = _mod("vllm.model_executor.layers.rotary_embedding.base")
        vmerb.RotaryEmbeddingBase = object  # type: ignore[attr-defined]
        vmer.base = vmerb  # type: ignore[attr-defined]
        vmel.rotary_embedding = vmer  # type: ignore[attr-defined]
        vme.layers = vmel  # type: ignore[attr-defined]
        vllm_mod.model_executor = vme  # type: ignore[attr-defined]

    if not _has_real_pkg("torch_tpu"):
        tt = _mod("torch_tpu", is_pkg=True)
        tti = _mod("torch_tpu._internal", is_pkg=True)
        ttp = _mod("torch_tpu._internal.pallas")
        ttp.jax_op = lambda _n, fn, **_kw: fn  # type: ignore[attr-defined]
        ttp.JaxCallable = object  # type: ignore[attr-defined]
        ttp.pallas = ttp  # type: ignore[attr-defined]
        tti.pallas = ttp  # type: ignore[attr-defined]
        ttc = _mod("torch_tpu._internal.compile", is_pkg=True)
        ttcb = _mod("torch_tpu._internal.compile._backend")
        ttcb.TpuBackend = object  # type: ignore[attr-defined]
        ttcs = _mod("torch_tpu._internal.compile.split_compiler")
        ttcs._SplitCompiledExecutable = object  # type: ignore[attr-defined]
        ttce = _mod("torch_tpu._internal.compile.torch_tpu_compiled_executable")
        ttce.NoOpCompiledArtifact = object  # type: ignore[attr-defined]
        ttce.TorchTpuCompiledExecutable = object  # type: ignore[attr-defined]
        ttc._backend = ttcb  # type: ignore[attr-defined]
        ttc.split_compiler = ttcs  # type: ignore[attr-defined]
        ttc.torch_tpu_compiled_executable = ttce  # type: ignore[attr-defined]
        tti.compile = ttc  # type: ignore[attr-defined]
        ttprof = _mod("torch_tpu._internal.profiler")
        ttprof.TpuProfilerConfig = object  # type: ignore[attr-defined]
        tti.profiler = ttprof  # type: ignore[attr-defined]
        tt._internal = tti  # type: ignore[attr-defined]

        src_pkg = REPO_ROOT / "src" / "vllm_torchtpu"
        for pkg, rel in (
            ("vllm_torchtpu.layers", "layers"),
            ("vllm_torchtpu.layers.adapter", "layers/adapter"),
            ("vllm_torchtpu.layers.adapter.sample", "layers/adapter/sample"),
        ):
            m = _mod(pkg, is_pkg=True)
            m.__path__ = [str(src_pkg / rel)]  # type: ignore[attr-defined]
        rej = _mod("vllm_torchtpu.layers.adapter.sample.rejection_sampler")
        rej.PLACEHOLDER_TOKEN_ID = -1  # type: ignore[attr-defined]
        rej.TEMPERATURE_EPS = 1e-5  # type: ignore[attr-defined]
        rej.assemble_rejection_output = lambda *a, **k: (None, None)  # type: ignore[attr-defined]
        tkp = _mod("vllm_torchtpu.layers.adapter.sample.top_k_top_p")
        tkp.CANDIDATE_BLOCK = 128  # type: ignore[attr-defined]
        tkp.MASKED_LOGIT_VALUE = -1e10  # type: ignore[attr-defined]
        tkp.SAMPLING_EPS = 1e-5  # type: ignore[attr-defined]
        tkp.apply_top_k_top_p = lambda logits, k, p: logits  # type: ignore[attr-defined]
        tkp.gumbel_noise_from_uniform = lambda u: u  # type: ignore[attr-defined]
        tkp.topp_mask = lambda logits, p: logits  # type: ignore[attr-defined]


def test_02357a04bb_base_and_layer1_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify preserved 02357a04bb native features and Layer 1 Mooncake size."""
    from vllm_torchtpu import envs as root_envs
    from vllm_torchtpu.models.qwen4_exp.experimental import plan

    mooncake = REPO_ROOT / "src/vllm_torchtpu/offload/mooncake_pool.py"
    assert mooncake.stat().st_size == 43750

    tpu_worker_src = (
        REPO_ROOT / "src/vllm_torchtpu/worker/tpu_worker.py"
    ).read_text()
    assert "def _kv_cache_size_pinned(" in tpu_worker_src
    assert "profile_skipped = self._kv_cache_size_pinned()" in tpu_worker_src

    assert plan.REFERENCE_ENV["VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"] == (
        "bool",
        False,
    )
    for flag in (
        "VLLM_TPU_DIRECT_DISPATCH",
        "VLLM_TPU_FP4_DECODE_EXPERTS",
        "VLLM_TPU_VFY_FOLD_STATE",
        "VLLM_TPU_VPS_GATHER_ONE",
        "VLLM_TPU_MK_L47_SINK_OFF",
        "VLLM_TPU_B128_HC_DECODE_SAFE",
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST",
        "VLLM_TPU_C128_FAST_COLLECTIVES",
    ):
        monkeypatch.delenv(flag, raising=False)
        vars(root_envs).pop(flag, None)
        assert getattr(root_envs, flag) is False

    monkeypatch.delenv("VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION", raising=False)
    vars(root_envs).pop("VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION", None)
    assert root_envs.VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION == 0


def test_layer2_shrihari_four_optimizations_default_off_and_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FirstTurnProbation, VFY_FOLD_STATE, VPS_GATHER_ONE, MK_L47_SINK_OFF."""
    from vllm_torchtpu.layers.adapter.sample import vp_sampler
    from vllm_torchtpu.models.qwen4_exp.experimental import plan
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_l47fold,
    )
    from vllm_torchtpu.offload.probation import FirstTurnProbation
    from vllm_torchtpu.runner.l4_samp2 import VrngCtl

    # 1. FirstTurnProbation lifecycle (ft2)
    held: set[bytes] = set()
    demoted: list[bytes] = []
    prob = FirstTurnProbation(
        holds=lambda k: k in held,
        demote=lambda ks: (demoted.extend(ks), len(ks))[1],
    )
    assert prob.on_finished([b"hash0001", b"hash0002"]) is True
    k1 = b"hash0001\x00\x00\x00\x00"
    k2 = b"hash0002\x00\x00\x00\x00"
    prob.on_stored([k1, k2])
    assert prob.flush() == 0
    held.update({k1, k2})
    assert prob.flush() == 2
    assert demoted == [k1, k2]
    assert prob.on_finished([b"hash0001", b"hash0002", b"hash0003"]) is False
    assert prob.counts["probation_returns"] == 1

    # 2. VFY_FOLD_STATE VrngCtl al_total buffer
    ctl = VrngCtl(seed=42, device=torch.device("cpu"))
    al = ctl.al_total()
    assert al.shape == (3,)
    assert al.dtype == torch.int64
    ctl.add_al(torch.tensor([2, 3, 1], dtype=torch.int32))
    assert ctl.al_total().tolist() == [2, 3, 1]

    # 3. VPS_GATHER_ONE single-call dim-1 pack/unpack bit-exactness
    calls = []

    def _fake_ag(tensor: torch.Tensor) -> torch.Tensor:
        calls.append(tensor.shape)
        return torch.cat([tensor, tensor], dim=1)

    vals = torch.tensor([[1.5, -2.25], [0.25, 3.75]], dtype=torch.float32)
    ids = torch.tensor([[10, 20], [30, 40]], dtype=torch.int32)
    sent = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    g_vals, g_ids, g_sent = vp_sampler._all_gather_packed(_fake_ag, (vals, ids, sent))
    assert len(calls) == 1
    assert calls[0] == (2, 5)
    assert torch.equal(g_vals, torch.cat([vals, vals], dim=1))
    assert torch.equal(g_ids, torch.cat([ids, ids], dim=1))
    assert torch.equal(g_sent, torch.cat([sent, sent], dim=1))

    # 4. MK_L47_SINK_OFF default-OFF and active safety guard with SHARED_SELECTION
    monkeypatch.delenv("VLLM_TPU_MK_L47_SINK_OFF", raising=False)
    vars(mk_envs).pop("VLLM_TPU_MK_L47_SINK_OFF", None)
    assert qwen38_l47fold.sink_off() is False

    monkeypatch.setenv("VLLM_TPU_MK_L47_SINK_OFF", "1")
    monkeypatch.setenv("VLLM_TPU_MK_L47_FOLD", "1")
    vars(mk_envs).pop("VLLM_TPU_MK_L47_SINK_OFF", None)
    vars(mk_envs).pop("VLLM_TPU_MK_L47_FOLD", None)
    assert qwen38_l47fold.sink_off() is True

    plan.unbind()
    monkeypatch.setenv("VLLM_TPU_QSA_DRAFT_SHARED_SELECTION", "0")
    assert qwen38_l47fold.sink_export_on() is False
    assert qwen38_l47fold.check_sink_off() is None

    monkeypatch.setenv("VLLM_TPU_QSA_DRAFT_SHARED_SELECTION", "1")
    with pytest.raises(ValueError, match="VLLM_TPU_MK_L47_SINK_OFF"):
        qwen38_l47fold.check_sink_off()


def test_compile_key_factors_default_off_invariance_and_active_differentiation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify turning flags ON changes compile keys while default-OFF omits them."""
    from vllm_torchtpu import envs as root_envs
    from vllm_torchtpu.compilation import tpu_compiler
    from vllm_torchtpu.models.qwen4_exp.experimental import (
        envs as exp_envs,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental import (
        hooks,
        plan,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs

    flags = (
        "VLLM_TPU_B128_HC_DECODE_SAFE",
        "VLLM_TPU_MK_L47_SINK_OFF",
        "VLLM_TPU_VFY_FOLD_STATE",
        "VLLM_TPU_VPS_GATHER_ONE",
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST",
        "VLLM_TPU_C128_FAST_COLLECTIVES",
        "VLLM_TPU_MK_SCAN_BOUND",
    )
    for flag in flags:
        monkeypatch.delenv(flag, raising=False)
        for mod in (root_envs, exp_envs, mk_envs):
            vars(mod).pop(flag, None)
    plan.unbind()

    base_tpu = tpu_compiler._tpu_compile_env_factors()
    base_plan = plan.compile_key_factors(None)
    base_exp = hooks._qwen4_exp_compile_key_factors(None)
    base_mk = mk_envs.compile_key_factors(None)

    for omitted in (
        "VLLM_TPU_B128_HC_DECODE_SAFE",
        "VLLM_TPU_MK_L47_SINK_OFF",
        "VLLM_TPU_VFY_FOLD_STATE",
        "VLLM_TPU_VPS_GATHER_ONE",
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST",
        "VLLM_TPU_C128_FAST_COLLECTIVES",
    ):
        assert omitted not in base_tpu
        assert omitted not in base_plan
        assert omitted not in base_exp["experimental_env"]
    assert base_mk["mk_env"]["VLLM_TPU_MK_SCAN_BOUND"] == "0"

    monkeypatch.setenv("VLLM_TPU_B128_HC_DECODE_SAFE", "1")
    for mod in (root_envs, exp_envs, mk_envs):
        vars(mod).pop("VLLM_TPU_B128_HC_DECODE_SAFE", None)
    plan.unbind()
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_B128_HC_DECODE_SAFE"]
        == "1"
    )
    assert plan.compile_key_factors(None)["VLLM_TPU_B128_HC_DECODE_SAFE"] is True
    assert (
        hooks._qwen4_exp_compile_key_factors(None)["experimental_env"][
            "VLLM_TPU_B128_HC_DECODE_SAFE"
        ]
        is True
    )
    assert (
        mk_envs.compile_key_factors(None)["mk_env"][
            "VLLM_TPU_B128_HC_DECODE_SAFE"
        ]
        is True
    )

    monkeypatch.setenv("VLLM_TPU_MK_SCAN_BOUND", "2")
    for mod in (root_envs, exp_envs, mk_envs):
        vars(mod).pop("VLLM_TPU_MK_SCAN_BOUND", None)
    assert mk_envs.compile_key_factors(None)["mk_env"]["VLLM_TPU_MK_SCAN_BOUND"] == "2"
