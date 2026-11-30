# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU unit tests for Wave 12-13 QSA & GDN prefill ports on za16."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vllm_torchtpu import envs  # noqa: E402


def _load_scg_module():
    """Load qsa_union_sc_gather math helpers with lightweight jax stubs on CPU."""
    import types

    stub_names = (
        "jax",
        "jax.numpy",
        "jax.experimental",
        "jax.experimental.pallas",
        "jax.experimental.pallas.tpu",
        "jax.experimental.pallas.tpu_sc",
        "jax.interpreters",
        "jax.interpreters.xla",
        "vllm_torchtpu.kernels.qwen4_exp.qsa_union_dense",
        "vllm_torchtpu.kernels.sparse_core",
        "vllm_torchtpu.kernels.sparse_core.core_map_helper",
    )
    saved = {k: sys.modules.get(k) for k in stub_names}
    try:
        jax_mod = types.ModuleType("jax")
        jax_mod.Array = object
        jax_mod.lax = types.SimpleNamespace(shift_right_logical=lambda a, b: a)
        jnp_mod = types.ModuleType("jax.numpy")
        jnp_mod.int32 = np.int32
        pl_mod = types.ModuleType("jax.experimental.pallas")
        pltpu_mod = types.ModuleType("jax.experimental.pallas.tpu")
        plsc_mod = types.ModuleType("jax.experimental.pallas.tpu_sc")
        pl_mod.tpu = pltpu_mod
        pl_mod.tpu_sc = plsc_mod
        exp_mod = types.ModuleType("jax.experimental")
        exp_mod.pallas = pl_mod
        interp_mod = types.ModuleType("jax.interpreters")
        xla_mod = types.ModuleType("jax.interpreters.xla")
        ud_mod = types.ModuleType("vllm_torchtpu.kernels.qwen4_exp.qsa_union_dense")
        sc_pkg = types.ModuleType("vllm_torchtpu.kernels.sparse_core")
        cmh_mod = types.ModuleType("vllm_torchtpu.kernels.sparse_core.core_map_helper")
        sys.modules.update({
            "jax": jax_mod,
            "jax.numpy": jnp_mod,
            "jax.experimental": exp_mod,
            "jax.experimental.pallas": pl_mod,
            "jax.experimental.pallas.tpu": pltpu_mod,
            "jax.experimental.pallas.tpu_sc": plsc_mod,
            "jax.interpreters": interp_mod,
            "jax.interpreters.xla": xla_mod,
            "vllm_torchtpu.kernels.qwen4_exp.qsa_union_dense": ud_mod,
            "vllm_torchtpu.kernels.sparse_core": sc_pkg,
            "vllm_torchtpu.kernels.sparse_core.core_map_helper": cmh_mod,
        })
        path = SRC / "vllm_torchtpu/kernels/qwen4_exp/qsa_union_sc_gather.py"
        spec = importlib.util.spec_from_file_location("_test_scg", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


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


class TestPrefillPortsOnZa16(unittest.TestCase):
    def test_flags_default_off_and_protected_files_clean(self):
        bool_flags = (
            "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT",
            "VLLM_TPU_GDN_RECURRENT_BATCH_DOT",
            "TPU_STREAMIDX_SC2_OVERLAP",
            "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS",
            "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE",
            "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE",
        )
        for name in bool_flags:
            with _temp_env(**{name: None}):
                self.assertFalse(getattr(envs, name), name)
            with _temp_env(**{name: "1"}):
                self.assertTrue(getattr(envs, name), name)
        with _temp_env(VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ=None):
            self.assertEqual(envs.VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ, 0)
        with _temp_env(VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ="16"):
            self.assertEqual(envs.VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ, 16)

        changed = set(
            subprocess.check_output(
                ["git", "-C", str(REPO), "diff", "--name-only", "HEAD"], text=True
            ).splitlines()
        )
        for p in (
            "src/vllm_torchtpu/layers/core/candidate_sampling.py",
            "src/vllm_torchtpu/layers/core/rejection_sampler.py",
            "src/vllm_torchtpu/layers/core/attention_metadata.py",
        ):
            self.assertNotIn(p, changed)

    def test_sc_gather_vmem_fit_exact_oom_fix_and_bucket_grid(self):
        scg = _load_scg_module()
        with self.assertRaises(ValueError) as ctx:
            scg.choose_gather_plan(
                32, 24576, workers=32, group_bytes=1024, width=128, repeat=1, lanes=8, vmem_fit=False
            )
        self.assertIn("425984", str(ctx.exception))

        plan = scg.choose_gather_plan(
            32, 24576, workers=32, group_bytes=1024, width=128, repeat=1, lanes=8, vmem_fit=True
        )
        self.assertEqual((plan.streams, plan.parts, plan.part_ranks), (2, 2, 12288))
        need = scg.gather_vmem_bytes(plan.streams, plan.part_ranks, group_bytes=1024, width=128, repeat=1, lanes=8)
        self.assertEqual(need, 262144)
        self.assertLessEqual(need, scg._GATHER_VMEM_BUDGET)

    def test_gdn_recurrent_batch_dot_numpy_parity(self):
        rng = np.random.default_rng(13)
        B, n_kq, n_v, d_k, d_v = 4, 4, 8, 128, 128
        v_per_kq = n_v // n_kq
        k_c = rng.standard_normal((B, n_kq, 1, d_k)).astype(np.float32)
        q_c = rng.standard_normal((B, n_kq, 1, d_k)).astype(np.float32)
        v_c = rng.standard_normal((B, n_v, 1, d_v)).astype(np.float32)
        state = rng.standard_normal((B, n_v, d_k, d_v)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9, (B, n_v, 1, 1)).astype(np.float32)
        gating = rng.uniform(0.5, 0.99, (B, n_v, 1, 1)).astype(np.float32)

        # Reference separate contractions
        s_ref = state * gating
        k_exp = np.repeat(k_c, v_per_kq, axis=1)
        q_exp = np.repeat(q_c, v_per_kq, axis=1)
        v_upd_ref = np.einsum("bhik,bhkv->bhiv", k_exp, s_ref)
        v_new_ref = beta * (v_c - v_upd_ref)
        out_dec_ref = np.einsum("bhik,bhkv->bhiv", q_exp, s_ref)
        qk = np.sum(q_exp * k_exp, axis=-1, keepdims=True)
        out_ref = out_dec_ref + qk * v_new_ref

        # Batched [k, q] contraction
        kq_merged = np.repeat(np.concatenate([k_c, q_c], axis=2), v_per_kq, axis=1)
        kq_proj = np.einsum("bhmk,bhkv->bhmv", kq_merged, s_ref)
        v_upd_batched = kq_proj[:, :, :1, :]
        out_dec_batched = kq_proj[:, :, 1:, :]
        v_new_batched = beta * (v_c - v_upd_batched)
        out_batched = out_dec_batched + qk * v_new_batched

        np.testing.assert_allclose(v_new_batched, v_new_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(out_batched, out_ref, atol=1e-5, rtol=1e-5)

    def test_ast_and_source_wiring(self):
        for rel in (
            "kernels/qwen4_exp/qsa_union_sc_gather.py",
            "kernels/qwen4_exp/request_types.py",
            "kernels/qwen4_exp/qsa.py",
            "kernels/qwen4_exp/pooled_qsa.py",
            "kernels/deepseek_v4/streamindex_topk/streamindex_topk.py",
            "kernels/gdn/v3/compute_gdn.py",
            "kernels/gdn/v3/compute_kda.py",
        ):
            ast.parse((SRC / "vllm_torchtpu" / rel).read_text())


if __name__ == "__main__":
    unittest.main()
