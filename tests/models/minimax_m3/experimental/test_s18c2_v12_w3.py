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
"""WS3B compliant Decode profile (`agentx-disagg-decode-s18c2-v12-w3`) and
low-batch TP all-reduce / pt32 / fp8_widen invariants."""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import experimental  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental import (  # noqa: E402
    plan as model_plan,
)
from vllm_torchtpu.models.minimax_m3.experimental import (  # noqa: E402
    profiles,
    variants,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (  # noqa: E402
    e4m3_dot,
    page_table,
)

PROFILE = "agentx-disagg-decode-s18c2-v12-w3"
BASE_PROFILE = "agentx-disagg-decode-s18c2-v12"


def _cfg(profile: str, dcp: int = 8):
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=list(experimental._ARCHITECTURES)),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
            enable_expert_parallel=True,
        ),
        speculative_config=SimpleNamespace(method="dspark"),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        additional_config={"model_plan": {"profile": profile}},
    )


def test_w3_profile_delta_from_v12():
    base = profiles.PROFILES[BASE_PROFILE]
    w3 = profiles.PROFILES[PROFILE]
    assert set(w3) == set(variants.VARIANTS)
    diff = {k: w3[k] for k in w3 if w3[k] != base[k]}
    assert diff == {
        "tp_ar_oneshot_rows": ("8-32",),
        "tp_ar_rh_wire": ("e4m3",),
        "tp_ar_rh_bf16_rows": ("512",),
        "fused_residual_ar": ("0",),
        "fused_residual_ar_rh_epilogue": ("off",),
        "fp8_widen_linears": (
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-512",
        ),
        "fp8_widen_row_split": ("on",),
        "pt16": ("off",),
    }


def test_w3_profile_compliance_and_draft_safety():
    vals = model_plan.knob_values(_cfg(PROFILE))
    # Compliant FP8/BF16 wires only — strictly no int8 wires.
    assert vals["tp_ar_rh_wire"] == "e4m3"
    assert vals["tp_ar_rh_bf16_rows"] == 512
    assert vals["sp_qrs"] is False
    assert vals["sp_qrs_payload"] == "e4m3"
    assert vals["dcp_heads_merge_rh_i8_min_tokens"] == 0
    # Low-batch oneshot B1..B4 (8..32), hier at 40..64, residual_ar off so
    # fp8_split (48..96) and fp8_widen_linears (97..512) stay active.
    assert vals["tp_ar_oneshot_rows"] == "8-32"
    assert vals["tp_ar_small_path"] == "hier"
    assert vals["tp_ar_cost_estimate"] is True
    assert vals["fused_residual_ar"] == 0
    assert vals["fused_residual_ar_rh_epilogue"] is False
    # Preserve proven v12 DCP send_merge, lossless e4m3 dense MLPs, 32-row
    # sampler top-p chunking, and DSpark draft AR+MLP / AR+QKV fusion.
    assert vals["fp8_draft_linears"] is False
    assert vals["msa_local_heads_glue"] is False
    assert vals["dcp_fused_comms"] == ""
    assert vals["dcp_send_merge"] == "16-16;32-32;192-512"
    assert vals["nvfp4_dense"] is False
    assert vals["nvfp4_dense_max_rows"] == 0
    assert vals["sampler_mask_row_chunk"] == 0
    assert vals["sampler_topp_row_chunk"] == 32
    assert vals["fp8_widen_row_split"] is True
    # Negative control: int8 wires remain rejected by knob parser.
    for bad in ("i8", "int8", "i4"):
        with pytest.raises(ValueError):
            variants.KNOBS["tp_ar_rh_wire"].parse(bad)


def test_w3_pt32_decode_hbm_headroom(monkeypatch):
    """pt16=off (pt32) fits mns=64 x 1M / DCP=8 in 256 KiB <= 768 KiB SMEM with
    zero forward splitting and never packs or hits the 65,536-page pt16 cap."""
    cfg = _cfg(PROFILE, dcp=8)
    assert page_table.entry_bytes(cfg) == 4
    budget = page_table.smem_budget_bytes(cfg)
    assert budget == page_table.INT32_MAX_BYTES == 768 * 1024
    # 1M max_model_len / (128 block_size * DCP 8) = 1024 physical pages/seq.
    pages_per_seq = 1024
    mns = 64
    assert mns * pages_per_seq * page_table.entry_bytes(cfg) == 256 * 1024 <= budget
    # Unpacked int32 even above MAX_PAGES=65536 and above INT32_MAX_BYTES.
    model_plan.pin_value("pt16", False, monkeypatch)
    big = jnp.arange(200_000, dtype=jnp.int32)
    out = page_table.prefetch(big, num_pages=page_table.MAX_PAGES + 1000)
    assert out.dtype == jnp.int32 and not page_table.is_packed(out)


def test_w3_fp8_widen_dense_down_proj_512():
    """mlp.down_proj [1536, 6144] at 512 rows fits widen_matmul whole in VMEM."""
    assert e4m3_dot.widen_matmul_applies(512, 1536, 6144)
    assert e4m3_dot.widen_row_pieces(512, 1536, 6144) == 0
    assert e4m3_dot.widen_matmul_vmem_bytes(512, 1536, 6144) <= e4m3_dot.MAX_VMEM_LIMIT


def test_pallas_all_reduce_small_path_preserves_cost_estimate(monkeypatch):
    """Regression test: arm() rebuilding op under tp_ar_small_path=hier must
    forward estimate=cost_estimate_on(), not drop it back to False."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    torch = pytest.importorskip("torch")

    built_estimates = []

    def fake_make_op(*args, estimate=False, **kwargs):
        built_estimates.append(estimate)
        return lambda x, rank: x

    fake_mesh = SimpleNamespace(size=8, axis_names=("x",))
    fake_tp = SimpleNamespace(ranks=list(range(8)), world_size=8, cpu_group=None)
    monkeypatch.setattr(par, "_ARMED", None)
    monkeypatch.setattr(par, "_SMALL_AR_ARMED", False)
    monkeypatch.setattr(par, "_SMALL_AR_PATH", "hier")
    monkeypatch.setattr(par, "_COST_ESTIMATE_OPT", True)
    monkeypatch.setattr(par, "_ONESHOT_ROWS", (8, 32))
    monkeypatch.setattr(par, "_ONESHOT_SET", True)
    monkeypatch.setattr(par, "_refusal", lambda: None)
    monkeypatch.setattr(par, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(par, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(par.parallel_state, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(par, "_hier_table", lambda mesh, n, h: None)
    monkeypatch.setattr(par, "_rh_table", lambda mesh, n: None)
    monkeypatch.setattr(par, "_small_table", lambda mesh: np.zeros((3, 8), np.int32))
    monkeypatch.setattr(par, "_make_op", fake_make_op)
    monkeypatch.setattr(par, "_selftest", lambda *a, **k: [])
    monkeypatch.setattr(
        par, "_qar_selftest", lambda *a, **k: {"rank": 0, "rel": 0.0, "digest": 1.0}
    )
    monkeypatch.setattr(par, "_make_draft_op", lambda op, *a, **k: op)
    monkeypatch.setattr(par, "_gather", lambda obj: [obj] * 8)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", 589824, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_QAR_MIN_TOKENS", 0, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_AR_QDQ_ROWS", 0, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_SMALL_ALL_GATHER", False, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES", 0, raising=False)
    monkeypatch.setattr(par, "_ROW_RS", par.RowReduceScatter())
    monkeypatch.setattr(
        par,
        "ep_mesh_index",
        lambda: 0,
    )
    # Bypass sorted(mesh_index) check by returning distinct indices on first gather.
    calls = {"n": 0}

    def fake_gather(obj):
        calls["n"] += 1
        if calls["n"] == 1:
            return [{"refusal": None, "mesh_index": i} for i in range(8)]
        return [obj] * 8

    monkeypatch.setattr(par, "_gather", fake_gather)
    assert par.arm(6144, torch.device("cpu"))
    assert built_estimates == [True, True], built_estimates


def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:
        pytest.skip(f"no deviceless tpu7x topology: {e}")


@pytest.mark.parametrize("rows", [8, 16, 32, 48, 64])
def test_oneshot_compiles_deviceless_for_tpu7x(rows):
    """tp_all_reduce_oneshot with estimate=True and unchecked DMAs lowers
    deviceless for tpu7x:2x2x1 across the full B1..B8 (8..64) range."""
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = Mesh(np.array(topo.devices[:8]), ("x",))
    sh = NamedSharding(mesh, P("x"))
    x = jax.ShapeDtypeStruct((8 * rows, 6144), jnp.bfloat16, sharding=sh)
    ranks = jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh)
    fn = jax.jit(
        jax.shard_map(
            lambda a, r: flat.all_reduce_oneshot(a, r, 8, estimate=True),
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn.lower(x, ranks).compile()


def test_widen_dense_down_proj_512_compiles_deviceless_for_tpu7x():
    """mlp.down_proj [512, 1536] x [1536, 6144] lowers deviceless for tpu7x."""
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((512, 1536), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((1536, 6144), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((6144,), jnp.bfloat16, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        e4m3_dot.widen_matmul.lower(x, w, s).compile()
