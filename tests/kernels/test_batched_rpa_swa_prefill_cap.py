"""Unit tests for TPU_BATCHED_RPA_SWA_PREFILL_BKV_CAP in batched_rpa."""
from __future__ import annotations

import pathlib
import sys
import types

import jax.numpy as jnp
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _ensure_stubs() -> None:
    for pkg_name, pkg_path in [
        ("vllm_torchtpu", _SRC_ROOT / "vllm_torchtpu"),
        ("vllm_torchtpu.kernels", _SRC_ROOT / "vllm_torchtpu" / "kernels"),
        (
            "vllm_torchtpu.kernels.experimental",
            _SRC_ROOT / "vllm_torchtpu" / "kernels" / "experimental",
        ),
        (
            "vllm_torchtpu.kernels.experimental.batched_rpa",
            _SRC_ROOT / "vllm_torchtpu" / "kernels" / "experimental" / "batched_rpa",
        ),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod


_ensure_stubs()

from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from vllm_torchtpu.kernels.experimental.batched_rpa import (  # noqa: E402
    configs as brpa_cfg,
    wrapper as brpa_wrap,
)


class _FakeTpu7x:
    generation = 7
    mxu_column_size = 256
    num_lanes = 128
    num_sublanes = 8
    vmem_capacity_bytes = 64 * 1024 * 1024
    bf16_ops_per_second = 2.3e15
    fp8_ops_per_second = 4.6e15
    chip_version = pltpu.ChipVersion.TPU_7X


def _make_cfgs(sliding_window: int | None):
    mcfg = brpa_cfg.ModelConfigs(
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=128,
        sliding_window=sliding_window,
        sm_scale=128**-0.5,
        mask_value=float(jnp.finfo(jnp.bfloat16).min),
    )
    scfg = brpa_cfg.ServingConfigs(
        num_seqs=16,
        num_page_indices=512,
        total_q_tokens=8192,
        page_size=512,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=brpa_cfg.KVLayout.SEQ_ALONG_LANE,
    )
    return mcfg, scfg


def test_swa512_prefill_bkv_cap_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FakeTpu7x())
    vmem = 64 * 1024 * 1024

    # Default off: SWA-512 prefill picks bq=bkv=1024 (or larger), wasting 75% masked compute.
    monkeypatch.delenv("TPU_BATCHED_RPA_SWA_PREFILL_BKV_CAP", raising=False)
    monkeypatch.delenv("TPU_BATCHED_RPA_SWA_PREFILL_BQ_C_SZ", raising=False)
    monkeypatch.delenv("TPU_BATCHED_RPA_SWA_PREFILL_BATCH_SIZE", raising=False)
    mcfg_swa, scfg = _make_cfgs(512)
    _, p_default = brpa_wrap.calculate_block_sizes(mcfg_swa, scfg, vmem)
    assert p_default.bkv_sz >= 1024 and p_default.bq_sz >= 1024

    # Opt-in on: SWA-512 prefill clamps bq=bkv=512 (2x compute & KV DMA savings).
    monkeypatch.setenv("TPU_BATCHED_RPA_SWA_PREFILL_BKV_CAP", "1")
    _, p_capped = brpa_wrap.calculate_block_sizes(mcfg_swa, scfg, vmem)
    assert p_capped.bkv_sz == 512 and p_capped.bq_sz == 512

    # Optional bq_c_sz override applies cleanly when dividing bq_sz.
    monkeypatch.setenv("TPU_BATCHED_RPA_SWA_PREFILL_BQ_C_SZ", "256")
    _, p_bqc = brpa_wrap.calculate_block_sizes(mcfg_swa, scfg, vmem)
    assert p_bqc.bq_sz == 512 and p_bqc.bq_c_sz == 256 and p_bqc.bkv_sz == 512

    # Global NoPE (sliding_window=None) and DSpark (sliding_window=32768) are unaffected.
    mcfg_global, _ = _make_cfgs(None)
    _, p_global = brpa_wrap.calculate_block_sizes(mcfg_global, scfg, vmem)
    assert p_global == p_default

    mcfg_dspark, _ = _make_cfgs(32768)
    _, p_dspark = brpa_wrap.calculate_block_sizes(mcfg_dspark, scfg, vmem)
    assert p_dspark == p_default
