"""Unit tests for TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_SZ (DSpark SWA-32768 decode)."""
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


def _make_dspark_cfgs(sliding_window: int | None):
    mcfg = brpa_cfg.ModelConfigs(
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=128,
        sliding_window=sliding_window,
        sm_scale=128**-0.5,
        mask_value=float(jnp.finfo(jnp.bfloat16).min),
    )
    scfg = brpa_cfg.ServingConfigs(
        num_seqs=64,
        num_page_indices=1280,
        total_q_tokens=512,
        page_size=512,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=brpa_cfg.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=8,
    )
    return mcfg, scfg


def test_long_swa_decode_bkv_default_off_and_dspark_9728(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FakeTpu7x())
    vmem = 64 * 1024 * 1024

    monkeypatch.setenv("TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE", "32")
    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", "9728")
    monkeypatch.delenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_SZ", raising=False)
    monkeypatch.delenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BATCH_SIZE", raising=False)

    # Default OFF: DSpark SWA-32768 falls through to b8_k4096 (3 KV passes @ 8K ctx).
    d_def, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(32768), vmem)
    assert d_def.batch_size == 8 and d_def.bkv_sz == 4096

    # Global NoPE and SWA-512 keep their existing Stage-9 configs.
    d_global, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(None), vmem)
    assert d_global.batch_size == 4 and d_global.bkv_sz == 9728
    d_swa512, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(512), vmem)
    assert d_swa512.batch_size == 32 and d_swa512.bkv_sz == 512

    # Opt-in ON: DSpark SWA-32768 upgrades to b4_k9728 (single-pass 8K KV!),
    # while SWA-512 and global NoPE remain 100% identical.
    monkeypatch.setenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_SZ", "9728")
    d_opt, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(32768), vmem)
    assert d_opt.batch_size == 4 and d_opt.bkv_sz == 9728

    d_swa512_after, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(512), vmem)
    assert d_swa512_after == d_swa512
    d_global_after, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(None), vmem)
    assert d_global_after == d_global

    # Explicit batch override also respected on long SWA (and stays VMEM-safe).
    monkeypatch.setenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BATCH_SIZE", "2")
    d_bs2, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(32768), vmem)
    assert d_bs2.batch_size == 2 and d_bs2.bkv_sz == 9728
    monkeypatch.setenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BATCH_SIZE", "8")
    d_bs8, _ = brpa_wrap.calculate_block_sizes(*_make_dspark_cfgs(32768), vmem)
    assert d_bs8.batch_size == 8 and 4096 < d_bs8.bkv_sz <= 9728
