"""CPU parity & contract tests for Shot #3 + WT_E0 + WT_A5 on 9a4ae26fbf."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

SRC_ROOT = Path(__file__).resolve().parents[4] / "src" / "vllm_torchtpu"

NEW_FLAGS_DEFAULT_OFF = {
    "VLLM_TPU_ROUTER_TOPK_FAST": False,
    "VLLM_TPU_QSA_LOAD_FP8": False,
    "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8": False,
    "VLLM_TPU_FP8_LINEAR_FAST_QUANT": False,
    "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ": 0,
    "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE": False,
    "TPU_STREAMIDX_SC2_OVERLAP": False,
    "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT": False,
    "VLLM_TPU_QSA_UNION_LOCAL_TAKE": False,
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE": 0,
    "VLLM_TPU_QSA_PREFILL_UNION_DOT16": False,
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE": False,
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_envs_imports_only_stdlib():
    envs_path = SRC_ROOT / "envs.py"
    tree = ast.parse(envs_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), (
        "Non-stdlib imports in envs.py: "
        f"{sorted(imported - set(sys.stdlib_module_names))}"
    )


def test_new_flags_registered_default_off(monkeypatch: pytest.MonkeyPatch):
    for name in NEW_FLAGS_DEFAULT_OFF:
        monkeypatch.delenv(name, raising=False)
    envs_mod = _load_module("vllm_torchtpu.envs", SRC_ROOT / "envs.py")
    if "vllm_torchtpu" not in sys.modules:
        pkg = types.ModuleType("vllm_torchtpu")
        pkg.__path__ = [str(SRC_ROOT)]
        sys.modules["vllm_torchtpu"] = pkg
    sys.modules["vllm_torchtpu"].envs = envs_mod
    exp_pkg_name = "vllm_torchtpu.models.qwen4_exp.experimental"
    if exp_pkg_name not in sys.modules:
        for sub, p in (
            ("vllm_torchtpu.models", SRC_ROOT / "models"),
            ("vllm_torchtpu.models.qwen4_exp", SRC_ROOT / "models" / "qwen4_exp"),
            (exp_pkg_name, SRC_ROOT / "models" / "qwen4_exp" / "experimental"),
        ):
            m = types.ModuleType(sub)
            m.__path__ = [str(p)]
            sys.modules[sub] = m
    exp_envs = _load_module(
        f"{exp_pkg_name}.envs",
        SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "envs.py",
    )
    for name, expected in NEW_FLAGS_DEFAULT_OFF.items():
        assert name in envs_mod.environment_variables, f"Missing {name} in envs.py"
        assert getattr(envs_mod, name) == expected and type(
            getattr(envs_mod, name)
        ) is type(expected), f"{name} in envs.py not default off"
        assert getattr(exp_envs, name) == expected and type(
            getattr(exp_envs, name)
        ) is type(expected), f"{name} in experimental/envs.py not default off"


def test_router_topk_softmax_parity():
    rtk = _load_module("test_router_topk_mod", SRC_ROOT / "kernels" / "router_topk.py")
    rng = np.random.default_rng(42)
    for dtype in (jnp.bfloat16, jnp.float32):
        for rows in (16, 17):
            logits_np = rng.normal(loc=0.0, scale=2.0, size=(rows, 512)).astype(
                np.float32
            )
            # Inject exact ties at the strict row maximum in row 0.
            logits_np[0, 10] = logits_np[0, 5] = logits_np[0, 200] = 10.0
            logits = jnp.asarray(logits_np, dtype=dtype)
            w_fast, i_fast = rtk.select_softmax_renormalized(logits, 10, interpret=True)

            # Reference: f32 softmax -> topk -> renormalize.
            logits_f32 = logits.astype(jnp.float32)
            probs = jax.nn.softmax(logits_f32, axis=-1)
            ref_vals, ref_idx = jax.lax.top_k(probs, 10)
            ref_w = ref_vals / jnp.sum(ref_vals, axis=-1, keepdims=True)

            np.testing.assert_array_equal(
                np.asarray(i_fast[0, :3]), np.array([5, 10, 200])
            )
            np.testing.assert_allclose(
                np.asarray(w_fast), np.asarray(ref_w), rtol=1e-5, atol=1e-5
            )
            np.testing.assert_array_equal(np.asarray(i_fast), np.asarray(ref_idx))

            # Raw select parity on probs too.
            w_sel, i_sel = rtk.select(probs, 10, interpret=True)
            np.testing.assert_allclose(
                np.asarray(w_sel), np.asarray(ref_vals), rtol=1e-6
            )
            np.testing.assert_array_equal(np.asarray(i_sel), np.asarray(ref_idx))


def test_main_write_compact_indices_parity():
    if "vllm_torchtpu" not in sys.modules:
        pkg = types.ModuleType("vllm_torchtpu")
        pkg.__path__ = [str(SRC_ROOT)]
        sys.modules["vllm_torchtpu"] = pkg
    exp_pkg = "vllm_torchtpu.models.qwen4_exp.experimental"
    for sub, p in (
        ("vllm_torchtpu.models", SRC_ROOT / "models"),
        ("vllm_torchtpu.models.qwen4_exp", SRC_ROOT / "models" / "qwen4_exp"),
        (exp_pkg, SRC_ROOT / "models" / "qwen4_exp" / "experimental"),
        (
            f"{exp_pkg}.kernels",
            SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "kernels",
        ),
    ):
        m = types.ModuleType(sub)
        m.__path__ = [str(p)]
        sys.modules[sub] = m
    sys.modules[f"{exp_pkg}.envs"] = _load_module(
        f"{exp_pkg}.envs",
        SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "envs.py",
    )
    mw = _load_module(
        f"{exp_pkg}.kernels.main_write",
        SRC_ROOT
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "kernels"
        / "main_write.py",
    )
    rng = np.random.default_rng(7)
    for mask_np in (
        np.zeros(64, dtype=bool),
        np.ones(64, dtype=bool),
        rng.random(128) > 0.7,
        rng.random(128) > 0.2,
    ):
        for size in (16, 128):
            mask = jnp.asarray(mask_np)
            got = mw._compact_indices(mask, size, -1)
            (ref,) = jnp.nonzero(mask, size=size, fill_value=-1)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def test_qsa_rpa_preserves_cit_head_guard():
    rpa_src = (
        SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "kernels" / "qsa_rpa.py"
    ).read_text(encoding="utf-8")
    assert "(query.shape[1], kv_heads) == (24, 2)" in rpa_src
    plan_src = (
        SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "plan.py"
    ).read_text(encoding="utf-8")
    for key in (
        "VLLM_TPU_QSA_LOAD_FP8",
        "VLLM_TPU_FP8_LINEAR_FAST_QUANT",
        "VLLM_TPU_QSA_PREFILL_UNION_DOT16",
        "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT",
    ):
        assert key in plan_src


def test_pp_profile_env_flags_default_off(monkeypatch: pytest.MonkeyPatch):
    for name in ("TPU_PP_PROFILE_WARMUP", "TPU_PP_PROFILE_SAMPLES"):
        monkeypatch.delenv(name, raising=False)
    envs_mod = _load_module("vllm_torchtpu.envs", SRC_ROOT / "envs.py")
    assert "TPU_PP_PROFILE_WARMUP" in envs_mod.environment_variables
    assert "TPU_PP_PROFILE_SAMPLES" in envs_mod.environment_variables
    assert envs_mod.TPU_PP_PROFILE_WARMUP == 0
    assert envs_mod.TPU_PP_PROFILE_SAMPLES == 0
    tpu_runner_src = (SRC_ROOT / "runner" / "tpu_runner.py").read_text(encoding="utf-8")
    assert "measure_profile_point" in tpu_runner_src
    assert "TPU_PP_PROFILE_WARMUP" in tpu_runner_src
    assert "TPU_PP_PROFILE_SAMPLES" in tpu_runner_src


def test_prefill_vpu2_and_bitset_ranged_parity(monkeypatch: pytest.MonkeyPatch):
    if "vllm_torchtpu" not in sys.modules:
        pkg = types.ModuleType("vllm_torchtpu")
        pkg.__path__ = [str(SRC_ROOT)]
        sys.modules["vllm_torchtpu"] = pkg
    envs_mod = _load_module("vllm_torchtpu.envs", SRC_ROOT / "envs.py")
    sys.modules["vllm_torchtpu"].envs = envs_mod
    logger_mod = types.ModuleType("vllm_torchtpu.logger")
    import logging

    def _mock_init_logger(name: str) -> logging.Logger:
        lg = logging.getLogger(name)
        lg.info_once = lg.info  # type: ignore[attr-defined]
        lg.warning_once = lg.warning  # type: ignore[attr-defined]
        return lg

    logger_mod.init_logger = _mock_init_logger
    sys.modules["vllm_torchtpu.logger"] = logger_mod
    exp_pkg = "vllm_torchtpu.models.qwen4_exp.experimental"
    for sub, p in (
        ("vllm_torchtpu.models", SRC_ROOT / "models"),
        ("vllm_torchtpu.models.qwen4_exp", SRC_ROOT / "models" / "qwen4_exp"),
        (exp_pkg, SRC_ROOT / "models" / "qwen4_exp" / "experimental"),
        (
            f"{exp_pkg}.kernels",
            SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "kernels",
        ),
    ):
        m = types.ModuleType(sub)
        m.__path__ = [str(p)]
        sys.modules[sub] = m
    sys.modules[f"{exp_pkg}.envs"] = _load_module(
        f"{exp_pkg}.envs",
        SRC_ROOT / "models" / "qwen4_exp" / "experimental" / "envs.py",
    )
    bsg = _load_module(
        f"{exp_pkg}.kernels.block_sparse_gqa_prefill",
        SRC_ROOT
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "kernels"
        / "block_sparse_gqa_prefill.py",
    )
    qud = _load_module(
        f"{exp_pkg}.kernels.qsa_union_dense",
        SRC_ROOT
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "kernels"
        / "qsa_union_dense.py",
    )
    bounds = qud.gather_chunk_bounds(100, 8, 1.8)
    assert len(bounds) == 8 and bounds[0][0] == 0 and bounds[-1][1] == 100
    assert all(b0 < b1 for b0, b1 in bounds)

    # Verify VPU=2 + paired-page geometry (TP1 PP=8 query_block=256, kv_tile=512,
    # query_tile=64) shapes cleanly via jax.eval_shape under TPU7x abstract mesh.
    monkeypatch.setenv("VLLM_TPU_QSA_PREFILL_VPU", "2")
    monkeypatch.setenv("VLLM_TPU_QSA_PREFILL_BITSET_RANGED", "1")
    shape = jax.ShapeDtypeStruct
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=2, platform="tpu"
        ),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        out = jax.eval_shape(
            lambda q, g, b, lens, t, c, s: bsg.block_sparse_gqa_attention(
                q,
                g,
                b,
                lens,
                t,
                c,
                s,
                ratio=4,
                kv_heads=2,
                query_block=256,
                kv_tile=512,
                query_tile=64,
                k_scale=1.0,
                v_scale=1.0,
            ),
            shape((512, 24, 256), jnp.bfloat16),
            shape((512, 24, 256), jnp.bfloat16),
            shape((512, 16), jnp.int32),
            shape((512,), jnp.int32),
            shape((512, 2), jnp.int32),
            shape((4, 3200, 1, 4, 256), jnp.float8_e4m3fn),
            shape((2,), jnp.int32),
        )
    assert out[0].shape == (512, 24, 256) and out[0].dtype == jnp.bfloat16


def test_shot5_fp4_w4a8_sc_fp8_and_robust_slope_flags(
    monkeypatch: pytest.MonkeyPatch,
):
    for name in ("TPU_MOE_NONEP_FP4_W4A8", "TPU_PP_PROFILE_ROBUST_SLOPE"):
        monkeypatch.delenv(name, raising=False)
    envs_mod = _load_module("vllm_torchtpu.envs", SRC_ROOT / "envs.py")
    assert envs_mod.TPU_MOE_NONEP_FP4_W4A8 is False
    assert envs_mod.TPU_PP_PROFILE_ROBUST_SLOPE is False

    exp_pkg = "vllm_torchtpu.models.qwen4_exp.experimental"
    nonep_pkg = f"{exp_pkg}.kernels.nonep_moe"
    if nonep_pkg not in sys.modules:
        m = types.ModuleType(nonep_pkg)
        m.__path__ = [
            str(
                SRC_ROOT
                / "models"
                / "qwen4_exp"
                / "experimental"
                / "kernels"
                / "nonep_moe"
            )
        ]
        sys.modules[nonep_pkg] = m
    sys.modules["vllm_torchtpu.logger"] = types.SimpleNamespace(
        init_logger=lambda name: types.SimpleNamespace(
            info_once=lambda *a, **k: None,
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
        )
    )
    gmm_v2_mod = _load_module(
        f"{nonep_pkg}.gmm_v2",
        SRC_ROOT
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "kernels"
        / "nonep_moe"
        / "gmm_v2.py",
    )
    fmg = _load_module(
        f"{nonep_pkg}.fused_moe_gmm",
        SRC_ROOT
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "kernels"
        / "nonep_moe"
        / "fused_moe_gmm.py",
    )

    shape = jax.ShapeDtypeStruct
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=2, platform="tpu"
        ),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        w1 = shape((512, 2560, 1280), jnp.float4_e2m1fn)
        w1_s = shape((512, 20, 1, 1280), jnp.float32)
        kw = dict(
            activation="silu",
            use_sparse_core=True,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            padded_hidden_size=2560,
        )
        hs = shape((6400, 2560), jnp.bfloat16)
        assert not fmg.nonep_fp8_dispatch_ok(
            hs, w1, w1_s, None, None, fp4_w4a8=False, **kw
        )
        assert fmg.nonep_fp8_dispatch_ok(
            hs, w1, w1_s, None, None, fp4_w4a8=True, **kw
        )
        cfgs1 = gmm_v2_mod.make_gmm_configs(
            shape((512, 2560), jnp.bfloat16),
            w1,
            w1_s,
            None,
            shape((512,), jnp.int32),
            shape((1,), jnp.int32),
            tile_info=gmm_v2_mod.calculate_tiling,
            vmem_limit_bytes=32 * 1024 * 1024,
            out_dtype=jnp.bfloat16,
            acc_dtype=None,
            zero_initialize=False,
            maybe_quantize_lhs=True,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            lhs_packed_fp8=True,
            fp4_w4a8=True,
        )
        assert cfgs1.lhs_cfgs.quant_dtype == jnp.float8_e4m3fn
        assert cfgs1.rhs_cfgs.should_dequantize_after_matmul
        assert cfgs1.tiles.bucket_base == 128 and cfgs1.tiles.tile_m >= 128
