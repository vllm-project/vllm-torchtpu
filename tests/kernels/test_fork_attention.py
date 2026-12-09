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
"""CPU and TPU tests for block-sparse fork attention."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fork_attention as fork_attn_pkg
from vllm_torchtpu.kernels.fork_attention import (
    kernel as fk,
)
from vllm_torchtpu.kernels.fork_attention.kernel import (
    pallas_fork_attention_jax,
    select_fork_attention_block_sizes,
    validate_fork_attention_budget,
)
from vllm_torchtpu.kernels.fork_attention.plan import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_Q,
    NEG_INF,
    build_block_sparse_plan_jax,
    validate_block_sizes,
)
from vllm_torchtpu.layers.adapter import fork_attention_ref as ref_mod
from vllm_torchtpu.layers.adapter.custom_ops import fork_attention_op as va
from vllm_torchtpu.layers.adapter.custom_ops import mamba_op_utils
from vllm_torchtpu.layers.adapter.custom_ops.fork_attention_op import (
    fork_attention,
    get_fork_attention_op,
)
from vllm_torchtpu.layers.adapter.fork_attention_ref import fork_attention_ref
from vllm_torchtpu.math_utils import align_to


def _build_block_sparse_plan_np(
    ranges: np.ndarray,
    block_q: int = DEFAULT_BLOCK_Q,
    block_k: int = DEFAULT_BLOCK_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference NumPy block-sparse plan builder used to verify JAX plan parity."""
    validate_block_sizes(block_q, block_k)
    seq_len = int(ranges.shape[1])
    tp_q = align_to(seq_len, block_q)
    tp_k = align_to(seq_len, block_k)
    nq = tp_q // block_q
    nk = tp_k // block_k

    r_pad = np.zeros((4, tp_q), dtype=np.int32)
    r_pad[:, :seq_len] = ranges.astype(np.int32)
    r_blk = r_pad.reshape(4, nq, block_q)
    lo1, hi1, lo2, hi2 = r_blk[0], r_blk[1], r_blk[2], r_blk[3]

    k0 = (np.arange(nk, dtype=np.int32) * block_k)[None, None, :]
    k1 = k0 + block_k

    has_any = (
        (hi1[:, :, None] > lo1[:, :, None])
        & (lo1[:, :, None] < k1)
        & (hi1[:, :, None] > k0)
    ) | (
        (hi2[:, :, None] > lo2[:, :, None])
        & (lo2[:, :, None] < k1)
        & (hi2[:, :, None] > k0)
    )
    has_all = (k1 <= seq_len) & (
        ((lo1[:, :, None] <= k0) & (hi1[:, :, None] >= k1))
        | ((lo2[:, :, None] <= k0) & (hi2[:, :, None] >= k1))
    )

    any_vis = np.any(has_any, axis=1)
    all_vis = np.all(has_all, axis=1)
    blk_mask = np.where(all_vis, 2, np.where(any_vis, 1, 0)).astype(np.int32)

    k_idx = np.zeros((nq, nk), dtype=np.int32)
    for qb in range(nq):
        active = np.flatnonzero(blk_mask[qb] > 0)
        if active.size == 0:
            continue
        cur = int(active[0])
        for kb in range(nk):
            if blk_mask[qb, kb] > 0:
                cur = kb
            k_idx[qb, kb] = cur
    return blk_mask, k_idx


def _dense_fork_attention_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Naive O(T^2) FP32 dense reference for dual-span fork attention."""
    seq_len, hq, _ = q.shape
    hkv = k.shape[1]
    groups = hq // hkv
    qf = q.float() * scaling
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)

    kb = torch.arange(seq_len, device=q.device)[None, :]
    lo1, hi1, lo2, hi2 = (ranges[i].long()[:, None] for i in range(4))
    vis = ((kb >= lo1) & (kb < hi1)) | ((kb >= lo2) & (kb < hi2))

    scores = torch.einsum("qhd,khd->qhk", qf, kf)
    scores = scores.masked_fill(~vis.unsqueeze(1), NEG_INF)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(vis.unsqueeze(1), probs, torch.zeros_like(probs))
    v_clean = torch.where(vis.any(dim=0)[:, None, None], vf, torch.zeros_like(vf))
    out = torch.einsum("qhk,khd->qhd", probs, v_clean)
    return out


def _make_multi_group_ranges(
    prefix_lens: list[int],
    branches_per_prefix: list[list[int]],
    total_len: int,
) -> tuple[np.ndarray, int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Build dual-span ranges for packed prefixes, branches, and padding."""
    ranges = np.zeros((4, total_len), dtype=np.int32)
    prefix_spans: list[tuple[int, int]] = []
    branch_spans: list[tuple[int, int]] = []

    at = 0
    for p_len in prefix_lens:
        ar = np.arange(p_len, dtype=np.int32)
        ranges[0, at : at + p_len] = at
        ranges[1, at : at + p_len] = at + ar + 1
        prefix_spans.append((at, at + p_len))
        at += p_len

    for (p0, p1), sfx_lens in zip(prefix_spans, branches_per_prefix):
        for m in sfx_lens:
            ar = np.arange(m, dtype=np.int32)
            ranges[0, at : at + m] = p0
            ranges[1, at : at + m] = p1
            ranges[2, at : at + m] = at
            ranges[3, at : at + m] = at + ar + 1
            branch_spans.append((at, at + m))
            at += m

    # Padding tokens keep empty [0, 0) ranges so no query attends to padded keys
    # (enabling all-padding Q-block DMA elision and zero NaN propagation).
    real_len = at
    return ranges, real_len, prefix_spans, branch_spans


@pytest.mark.parametrize(
    ("block_q", "block_k", "total_len"),
    [
        (256, 512, 1536),
        (128, 256, 1280),
        (128, 256, 1150),  # non-multiple of block_q / block_k
        (256, 384, 1200),  # non-dividing pair (lcm = 768)
    ],
)
def test_block_sparse_plan_jax_matches_numpy_and_flags_empty_full_partial(
    block_q: int, block_k: int, total_len: int
):
    # Prefix 0 is [0..511], prefix 1 is [512..639], group 0 branches cover
    # [640..1023], so Q-block [768..1023] is 100% group 0 branches seeing full
    # K-block 0 ([0..511]) -> guarantees full (2), partial (1), and empty (0).
    ranges_np, _, _, _ = _make_multi_group_ranges(
        prefix_lens=[512, 128],
        branches_per_prefix=[[256, 128], [40]],
        total_len=total_len,
    )
    bm_np, ki_np = _build_block_sparse_plan_np(
        ranges_np, block_q=block_q, block_k=block_k
    )
    bm_jax, ki_jax = build_block_sparse_plan_jax(
        jnp.asarray(ranges_np),
        seq_len=total_len,
        block_q=block_q,
        block_k=block_k,
    )
    np.testing.assert_array_equal(np.asarray(bm_jax), bm_np)
    np.testing.assert_array_equal(np.asarray(ki_jax), ki_np)

    # Active tiles point to themselves; empty tiles carry forward the nearest
    # active k_idx (or 0 if the entire row is empty).
    for qb in range(bm_np.shape[0]):
        active = np.flatnonzero(bm_np[qb] > 0)
        expected_cur = int(active[0]) if active.size > 0 else 0
        for kb in range(bm_np.shape[1]):
            if bm_np[qb, kb] > 0:
                expected_cur = kb
                assert ki_np[qb, kb] == kb
            else:
                assert ki_np[qb, kb] == expected_cur
    assert np.any(bm_np == 0)
    assert np.any(bm_np == 1)
    assert np.any(bm_np == 2)

    # Also verify seq_len=None (defaults to width) and seq_len < width (tail
    # K-block straddling seq_len cannot be marked full even if ranges cover it).
    bm_default, ki_default = build_block_sparse_plan_jax(
        jnp.asarray(ranges_np), seq_len=None, block_q=block_q, block_k=block_k
    )
    np.testing.assert_array_equal(np.asarray(bm_default), bm_np)
    np.testing.assert_array_equal(np.asarray(ki_default), ki_np)

    full_ranges = np.zeros((4, 512), dtype=np.int32)
    full_ranges[1, :] = 512
    bm_short, _ = build_block_sparse_plan_jax(
        jnp.asarray(full_ranges), seq_len=400, block_q=256, block_k=512
    )
    assert np.all(np.asarray(bm_short) == 1)


@pytest.mark.parametrize(
    (
        "total_len",
        "hq",
        "hkv",
        "head_dim",
        "block_q",
        "block_k",
        "dtype",
        "atol",
        "prefix_len",
        "branch_lens",
    ),
    [
        # Padded head_dim (D=160 -> dp=256, dp_reps=2), non-default tile, fp32.
        (512, 4, 2, 160, 128, 256, torch.float32, 1e-4, 256, [96, 80]),
        # Unpadded head_dim (D=128 -> dp_reps=1, _repeat_cols reps==1) + default tile.
        (
            1536,
            4,
            2,
            128,
            DEFAULT_BLOCK_Q,
            DEFAULT_BLOCK_K,
            torch.bfloat16,
            2e-2,
            512,
            [300, 300],
        ),
    ],
)
def test_pallas_fork_attention_cpu_interpret_parity_and_isolation(
    total_len: int,
    hq: int,
    hkv: int,
    head_dim: int,
    block_q: int,
    block_k: int,
    dtype: torch.dtype,
    atol: float,
    prefix_len: int,
    branch_lens: list[int],
):
    """Run the Pallas kernel body on CPU CI via force_tpu_interpret_mode."""
    torch.manual_seed(31)
    scaling = head_dim**-0.5

    ranges_np, real_len, prefix_spans, branch_spans = _make_multi_group_ranges(
        prefix_lens=[prefix_len],
        branches_per_prefix=[branch_lens],
        total_len=total_len,
    )
    bm_np, _ = _build_block_sparse_plan_np(ranges_np, block_q=block_q, block_k=block_k)
    assert np.any(bm_np == 0) and np.any(bm_np == 1) and np.any(bm_np == 2)

    q = torch.randn((total_len, hq, head_dim), dtype=dtype) * 0.5
    k = torch.randn((total_len, hkv, head_dim), dtype=dtype) * 0.5
    v = torch.randn((total_len, hkv, head_dim), dtype=dtype) * 0.5
    ranges_t = torch.from_numpy(ranges_np)
    ref = _dense_fork_attention_fp32(q, k, v, ranges_t, scaling)

    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc

    jax_dtype = jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32
    q_j = jnp.asarray(q.float().numpy(), dtype=jax_dtype)
    k_j = jnp.asarray(k.float().numpy(), dtype=jax_dtype)
    v_j = jnp.asarray(v.float().numpy(), dtype=jax_dtype)
    r_j = jnp.asarray(ranges_np)

    interpret = pltpu.InterpretParams(detect_races=True)
    pltpu.reset_tpu_interpret_mode_state()
    with pltpu.force_tpu_interpret_mode(interpret):
        out_auto = np.asarray(
            pallas_fork_attention_jax(
                q_j,
                k_j,
                v_j,
                r_j,
                scaling=scaling,
                block_q=block_q,
                block_k=block_k,
            ),
            dtype=np.float32,
        )
    assert ipc.races is not None and not ipc.races.races_found
    assert np.max(np.abs(out_auto[:real_len] - ref[:real_len].numpy())) < atol
    np.testing.assert_array_equal(
        out_auto[real_len:], np.zeros_like(out_auto[real_len:])
    )

    # Sibling isolation + mask_invalid_v=True against NaN tail V rows.
    k_mut, v_mut = k.clone(), v.clone()
    b1_s, b1_e = branch_spans[1]
    k_mut[b1_s:b1_e] = 50.0
    v_mut[b1_s:b1_e] = -50.0
    v_mut[real_len:] = float("nan")
    pltpu.reset_tpu_interpret_mode_state()
    with pltpu.force_tpu_interpret_mode(interpret):
        out_nan = np.asarray(
            pallas_fork_attention_jax(
                q_j,
                jnp.asarray(k_mut.float().numpy(), dtype=jax_dtype),
                jnp.asarray(v_mut.float().numpy(), dtype=jax_dtype),
                r_j,
                scaling=scaling,
                block_q=block_q,
                block_k=block_k,
                mask_invalid_v=True,
            ),
            dtype=np.float32,
        )
    assert ipc.races is not None and not ipc.races.races_found
    b0_s, b0_e = branch_spans[0]
    p0_s, p0_e = prefix_spans[0]
    assert np.all(np.isfinite(out_nan[:real_len]))
    np.testing.assert_array_equal(out_nan[p0_s:p0_e], out_auto[p0_s:p0_e])
    np.testing.assert_array_equal(out_nan[b0_s:b0_e], out_auto[b0_s:b0_e])
    # Must-fail control: perturbed sibling b1 itself must diverge.
    assert np.max(np.abs(out_nan[b1_s:b1_e] - out_auto[b1_s:b1_e])) > 1.0


def test_fork_attention_ref_excluded_from_compile_cache_key():
    from pathlib import Path

    from vllm_torchtpu.compilation import tpu_compiler

    assert ref_mod.__file__ is not None
    assert fk.__file__ is not None
    assert va.__file__ is not None
    ref_path = Path(ref_mod.__file__).resolve()
    hashed = {
        p.resolve()
        for p in tpu_compiler._iter_runtime_cache_key_files(tpu_compiler._source_root())
    }
    assert Path(fk.__file__).resolve() in hashed
    assert Path(va.__file__).resolve() in hashed
    assert ref_path not in hashed


@pytest.mark.parametrize(
    ("block_q", "block_k"),
    [(256, 512), (128, 256), (256, 384)],
)
def test_fork_attention_parity_vs_dense_fp32(block_q: int, block_k: int):
    torch.manual_seed(42)
    total_len = 1152
    hq, hkv, head_dim = 8, 2, 64
    scaling = head_dim**-0.5

    ranges_np, real_len, _, _ = _make_multi_group_ranges(
        prefix_lens=[512, 128],
        branches_per_prefix=[[256, 128], [40]],
        total_len=total_len,
    )
    bm_np, _ = _build_block_sparse_plan_np(ranges_np, block_q=block_q, block_k=block_k)
    assert np.any(bm_np == 2)

    q = torch.randn((total_len, hq, head_dim), dtype=torch.float32) * 0.5
    k = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    v = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    ranges_t = torch.from_numpy(ranges_np)

    dense_ref = _dense_fork_attention_fp32(q, k, v, ranges_t, scaling)
    tiled_out = fork_attention_ref(q, k, v, ranges_t, scaling, k_block=block_k)
    cpu_out = fork_attention(
        q, k, v, ranges_t, scaling, block_q=block_q, block_k=block_k
    )
    assert (tiled_out[:real_len] - dense_ref[:real_len]).abs().max().item() < 1e-5
    assert (cpu_out[:real_len] - dense_ref[:real_len]).abs().max().item() < 1e-5
    # Padded rows have empty ranges; verify the l_i > 0 denominator guard zeroes them.
    assert torch.equal(tiled_out[real_len:], torch.zeros_like(tiled_out[real_len:]))
    assert torch.equal(cpu_out[real_len:], torch.zeros_like(cpu_out[real_len:]))

    dense_bf16 = _dense_fork_attention_fp32(
        q.bfloat16(), k.bfloat16(), v.bfloat16(), ranges_t, scaling
    ).to(torch.bfloat16)
    cpu_bf16 = fork_attention(
        q.bfloat16(),
        k.bfloat16(),
        v.bfloat16(),
        ranges_t,
        scaling,
        block_q=block_q,
        block_k=block_k,
    )
    assert (
        cpu_bf16[:real_len].float() - dense_bf16[:real_len].float()
    ).abs().max().item() < 1e-3


def test_negative_control_no_cross_request_or_sibling_leakage():
    torch.manual_seed(7)
    total_len = 512
    hq, hkv, head_dim = 4, 2, 32
    scaling = head_dim**-0.5

    ranges_np, _, prefix_spans, branch_spans = _make_multi_group_ranges(
        prefix_lens=[160, 80],
        branches_per_prefix=[[48, 48], [40]],
        total_len=total_len,
    )
    q = torch.randn((total_len, hq, head_dim), dtype=torch.float32) * 0.5
    k = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    v = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    ranges_t = torch.from_numpy(ranges_np)

    base = fork_attention(q, k, v, ranges_t, scaling, block_q=128, block_k=256)

    # Perturb sibling branch 1 and unrelated group 1's prefix + branch massively.
    k_mut = k.clone()
    v_mut = v.clone()
    b1_s, b1_e = branch_spans[1]
    p2_s, p2_e = prefix_spans[1]
    b2_s, b2_e = branch_spans[2]
    for s, e in ((b1_s, b1_e), (p2_s, p2_e), (b2_s, b2_e)):
        k_mut[s:e] += 1000.0
        v_mut[s:e] -= 1000.0

    mutated = fork_attention(
        q, k_mut, v_mut, ranges_t, scaling, block_q=128, block_k=256
    )

    p0_s, p0_e = prefix_spans[0]
    b0_s, b0_e = branch_spans[0]
    assert torch.equal(mutated[p0_s:p0_e], base[p0_s:p0_e])
    assert torch.equal(mutated[b0_s:b0_e], base[b0_s:b0_e])
    assert (mutated[b1_s:b1_e] - base[b1_s:b1_e]).abs().max().item() > 1.0


def test_package_init_is_torch_free():
    assert not hasattr(fork_attn_pkg, "fork_attention")
    assert not hasattr(fork_attn_pkg, "get_fork_attention_op")
    # AST check: every module in kernels/fork_attention/ stays free of
    # torch/torch_tpu/vllm imports.
    assert fork_attn_pkg.__file__ is not None
    pkg_dir = Path(fork_attn_pkg.__file__).parent
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & {"torch", "torch_tpu", "vllm"}), (
            f"{py_file.name} imported forbidden modules: {imported}"
        )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, vllm_torchtpu.kernels.fork_attention; "
                "bad = {'torch', 'torch_tpu', 'vllm'} & set(sys.modules); "
                "assert not bad, f'fork_attention __init__ imported {sorted(bad)}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_fork_attention_cpu_torch_compile_fullgraph_parity():
    torch.manual_seed(17)
    total_len = 512
    hq, hkv, head_dim = 8, 2, 64
    scaling = head_dim**-0.5

    ranges_np, real_len, _, _ = _make_multi_group_ranges(
        prefix_lens=[256],
        branches_per_prefix=[[96, 80]],
        total_len=total_len,
    )
    q = torch.randn((total_len, hq, head_dim), dtype=torch.float32) * 0.5
    k = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    v = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    ranges_t = torch.from_numpy(ranges_np)

    @torch.compile(backend="eager", fullgraph=True)
    def _compiled(qt, kt, vt, rt):
        return fork_attention(qt, kt, vt, rt, scaling)

    compiled_out = _compiled(q, k, v, ranges_t)
    dense_ref = _dense_fork_attention_fp32(q, k, v, ranges_t, scaling)
    assert (compiled_out[:real_len] - dense_ref[:real_len]).abs().max().item() < 1e-5

    # Also exercise compiled CPU path with mask_invalid_v=True and NaN tail V rows.
    v_nan = v.clone()
    v_nan[real_len:] = float("nan")

    @torch.compile(backend="eager", fullgraph=True)
    def _compiled_mask_v(qt, kt, vt, rt):
        return fork_attention(qt, kt, vt, rt, scaling, mask_invalid_v=True)

    compiled_nan_out = _compiled_mask_v(q, k, v_nan, ranges_t)
    assert torch.isfinite(compiled_nan_out[:real_len]).all()
    assert (
        compiled_nan_out[:real_len] - dense_ref[:real_len]
    ).abs().max().item() < 1e-5


def test_negative_control_no_padding_or_nan_contamination():
    torch.manual_seed(11)
    total_len = 512
    hq, hkv, head_dim = 4, 2, 32
    scaling = head_dim**-0.5

    ranges_np, real_len, _, _ = _make_multi_group_ranges(
        prefix_lens=[180],
        branches_per_prefix=[[64, 64]],
        total_len=total_len,
    )
    assert real_len < total_len
    q = torch.randn((total_len, hq, head_dim), dtype=torch.float32) * 0.5
    k = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    v = torch.randn((total_len, hkv, head_dim), dtype=torch.float32) * 0.5
    ranges_t = torch.from_numpy(ranges_np)

    base = fork_attention(q, k, v, ranges_t, scaling, block_q=128, block_k=256)

    # Default mask_invalid_v=False isolates extreme finite values in padded tail.
    k_pad_mut = k.clone()
    v_pad_mut = v.clone()
    k_pad_mut[real_len:] = 5000.0
    v_pad_mut[real_len:] = -5000.0
    mutated_finite = fork_attention(
        q, k_pad_mut, v_pad_mut, ranges_t, scaling, block_q=128, block_k=256
    )
    assert torch.equal(mutated_finite[:real_len], base[:real_len])

    # mask_invalid_v=True additionally isolates NaN in padded tail V rows.
    v_pad_nan = v.clone()
    v_pad_nan[real_len:] = float("nan")
    mutated_nan = fork_attention(
        q,
        k_pad_mut,
        v_pad_nan,
        ranges_t,
        scaling,
        block_q=128,
        block_k=256,
        mask_invalid_v=True,
    )
    assert torch.equal(mutated_nan[:real_len], base[:real_len])
    assert torch.isfinite(mutated_nan[:real_len]).all()


def test_invalid_block_sizes_rejected():
    with pytest.raises(ValueError, match="block_q"):
        validate_block_sizes(64, 256)
    with pytest.raises(ValueError, match="block_q"):
        validate_block_sizes(192, 256)
    with pytest.raises(ValueError, match="block_k"):
        validate_block_sizes(128, 100)


def test_vmem_and_smem_budget_validation_rejects_oversized_configs(monkeypatch):
    # Allocate small CPU JAX tensors BEFORE patching default_backend to "tpu"
    # so pallas_fork_attention_jax exercises both live budget guards at entry.
    q_big_gqa = jnp.zeros((512, 16, 256), dtype=jnp.bfloat16)
    k_big_gqa = jnp.zeros((512, 1, 256), dtype=jnp.bfloat16)
    v_big_gqa = jnp.zeros((512, 1, 256), dtype=jnp.bfloat16)
    r_512 = jnp.zeros((4, 512), dtype=jnp.int32)

    q_smem = jnp.zeros((1024, 2, 128), dtype=jnp.bfloat16)
    k_smem = jnp.zeros((1024, 1, 128), dtype=jnp.bfloat16)
    v_smem = jnp.zeros((1024, 1, 128), dtype=jnp.bfloat16)
    r_1024 = jnp.zeros((4, 1024), dtype=jnp.int32)

    monkeypatch.setattr(fk.jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(
        fk.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            vmem_capacity_bytes=16 * 1024 * 1024,
            smem_capacity_bytes=1 * 1024 * 1024,
        ),
        raising=False,
    )
    # groups=16, block_q=256, block_k=512, dp=256 exceeds 85% of 16 MiB VMEM.
    with pytest.raises(ValueError, match="VMEM estimate"):
        pallas_fork_attention_jax(
            q_big_gqa,
            k_big_gqa,
            v_big_gqa,
            r_512,
            scaling=0.0625,
            block_q=256,
            block_k=512,
        )

    # Tighten SMEM cap to 256 B so (nq=8, nk=8) -> 512 B exceeds 85% SMEM
    # while keeping CPU test tensors small.
    monkeypatch.setattr(
        fk.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=256,
        ),
        raising=False,
    )
    with pytest.raises(ValueError, match="SMEM plan tables"):
        pallas_fork_attention_jax(
            q_smem,
            k_smem,
            v_smem,
            r_1024,
            scaling=0.125,
            block_q=128,
            block_k=128,
        )

    # Host-side pre-trace validation via explicit VMEM/SMEM caps (no PJRT needed).
    monkeypatch.setattr(fk.jax, "default_backend", lambda: "cpu")
    vmem_cap = validate_fork_attention_budget(
        seq_len=20480,
        hq=12,
        hkv=2,
        head_dim=256,
        elem_bytes=2,
        block_q=256,
        block_k=512,
        vmem_cap_bytes=64 * 1024 * 1024,
        smem_cap_bytes=1 * 1024 * 1024,
    )
    assert vmem_cap == 64 * 1024 * 1024
    with pytest.raises(ValueError, match="VMEM estimate"):
        validate_fork_attention_budget(
            seq_len=512,
            hq=16,
            hkv=1,
            head_dim=256,
            elem_bytes=2,
            block_q=256,
            block_k=512,
            vmem_cap_bytes=16 * 1024 * 1024,
        )
    with pytest.raises(ValueError, match="hkv > 0"):
        validate_fork_attention_budget(seq_len=512, hq=8, hkv=0, head_dim=128)
    with pytest.raises(ValueError, match="head_dim must be > 0"):
        validate_fork_attention_budget(seq_len=512, hq=8, hkv=2, head_dim=0)
    with pytest.raises(ValueError, match="elem_bytes must be > 0"):
        validate_fork_attention_budget(
            seq_len=512, hq=8, hkv=2, head_dim=128, elem_bytes=0
        )
    with pytest.raises(ValueError, match="multiple of lcm"):
        validate_fork_attention_budget(
            seq_len=0, hq=8, hkv=2, head_dim=128, block_q=256, block_k=512
        )
    with pytest.raises(ValueError, match="multiple of lcm"):
        validate_fork_attention_budget(
            seq_len=640, hq=8, hkv=2, head_dim=128, block_q=256, block_k=512
        )

    # _resolve_tpu_memory_caps rejects zero/negative TPU info capacities.
    monkeypatch.setattr(fk.jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(
        fk.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=0, smem_capacity_bytes=1024),
        raising=False,
    )
    with pytest.raises(ValueError, match="invalid vmem_capacity_bytes"):
        validate_fork_attention_budget(seq_len=512, hq=8, hkv=2, head_dim=128)
    monkeypatch.setattr(
        fk.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            vmem_capacity_bytes=64 * 1024 * 1024, smem_capacity_bytes=0
        ),
        raising=False,
    )
    with pytest.raises(ValueError, match="invalid smem_capacity_bytes"):
        validate_fork_attention_budget(seq_len=512, hq=8, hkv=2, head_dim=128)


def test_select_fork_attention_block_sizes_and_adapter_vmem_fallback(monkeypatch):
    monkeypatch.setattr(fk.jax, "default_backend", lambda: "cpu")
    warnings: list[str] = []
    monkeypatch.setattr(
        fk,
        "logger",
        SimpleNamespace(
            warning_once=lambda msg, *args: warnings.append(msg % args),
        ),
    )
    # First candidate (512, 512) fits on 64 MiB VMEM -> no fallback warning.
    assert select_fork_attention_block_sizes(
        groups=6,
        head_dim=256,
        elem_bytes=2,
        seq_len=20480,
        vmem_cap_bytes=64 * 1024 * 1024,
        smem_cap_bytes=1 * 1024 * 1024,
    ) == (512, 512)
    assert warnings == []

    # VMEM-budgeted tile selector falls back from (512, 512) -> (128, 512)
    # (11.25 MiB) under a 16 MiB VMEM cap and logs warning_once.
    assert select_fork_attention_block_sizes(
        groups=16,
        head_dim=256,
        elem_bytes=2,
        seq_len=20480,
        vmem_cap_bytes=16 * 1024 * 1024,
        smem_cap_bytes=1 * 1024 * 1024,
    ) == (128, 512)
    assert len(warnings) == 1
    assert "groups=16" in warnings[0]
    assert "dp=256" in warnings[0]
    assert "elem_bytes=2" in warnings[0]
    assert "seq_len=20480" in warnings[0]
    assert f"vmem_cap_bytes={16 * 1024 * 1024}" in warnings[0]
    assert f"smem_cap_bytes={1 * 1024 * 1024}" in warnings[0]
    assert "(128, 512)" in warnings[0]

    assert select_fork_attention_block_sizes(
        groups=16,
        head_dim=256,
        elem_bytes=2,
        seq_len=20480,
        vmem_cap_bytes=12 * 1024 * 1024,
        smem_cap_bytes=1 * 1024 * 1024,
    ) == (128, 256)
    # Explicit vmem_cap_bytes alone (seq_len=None, smem_cap_bytes=None) on CPU
    # must enforce the VMEM budget instead of silently returning default.
    assert select_fork_attention_block_sizes(
        groups=16,
        head_dim=256,
        elem_bytes=2,
        vmem_cap_bytes=16 * 1024 * 1024,
    ) == (128, 512)
    # On non-TPU hosts with NO explicit caps, seq_len alignment still applies.
    assert select_fork_attention_block_sizes(
        groups=4,
        head_dim=128,
        elem_bytes=2,
        seq_len=256,
    ) == (256, 256)
    with pytest.raises(ValueError, match="groups must be > 0"):
        select_fork_attention_block_sizes(groups=0, head_dim=128, elem_bytes=2)
    with pytest.raises(ValueError, match="head_dim must be > 0"):
        select_fork_attention_block_sizes(groups=4, head_dim=0, elem_bytes=2)
    with pytest.raises(ValueError, match="elem_bytes must be > 0"):
        select_fork_attention_block_sizes(groups=4, head_dim=128, elem_bytes=0)
    for bad_seq in (0, -128):
        with pytest.raises(ValueError, match="seq_len must be > 0"):
            select_fork_attention_block_sizes(
                groups=4, head_dim=128, elem_bytes=2, seq_len=bad_seq
            )
    with pytest.raises(ValueError, match="multiple of 128"):
        select_fork_attention_block_sizes(
            groups=4, head_dim=128, elem_bytes=2, seq_len=100
        )
    # Tight SMEM cap rejects every candidate cleanly.
    with pytest.raises(ValueError, match="No fork_attention tile candidate"):
        select_fork_attention_block_sizes(
            groups=4,
            head_dim=128,
            elem_bytes=2,
            seq_len=20480,
            vmem_cap_bytes=64 * 1024 * 1024,
            smem_cap_bytes=1024,
        )
    # Tight VMEM cap rejects every candidate cleanly.
    with pytest.raises(ValueError, match="No fork_attention tile candidate"):
        select_fork_attention_block_sizes(
            groups=32,
            head_dim=256,
            elem_bytes=2,
            vmem_cap_bytes=4 * 1024 * 1024,
        )

    # Exercise get_fork_attention_op -> _resolve_block_sizes(use_tpu_vmem_budget=True)
    # via get_shared_mamba_jax_op under a 16 MiB VMEM TPU for bf16, fp32, and
    # seq_len=256 alignment.
    from torch.tpu import pallas

    created: list[tuple[str, object, tuple[int, ...]]] = []

    class _FakeOp:
        def register_fake(self, fn):
            del fn

    monkeypatch.setattr(mamba_op_utils, "_shared_mamba_ops", {})
    monkeypatch.setattr(fk.jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(
        fk.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            vmem_capacity_bytes=16 * 1024 * 1024,
            smem_capacity_bytes=1 * 1024 * 1024,
        ),
        raising=False,
    )
    monkeypatch.setattr(
        pallas,
        "jax_op",
        lambda name, fn, donate_argnums=(): (
            created.append((name, fn, donate_argnums)) or _FakeOp()
        ),
    )
    get_fork_attention_op(16, 1, 256, 0.0625)  # (256, 512): 21.5 MiB -> (128, 512)
    get_fork_attention_op(
        8, 1, 256, 0.0625, elem_bytes=2
    )  # (256, 512): 13.5 MiB -> (256, 512)
    get_fork_attention_op(
        8, 1, 256, 0.0625, elem_bytes=4
    )  # (256, 512): 18.5 MiB -> (128, 512)
    get_fork_attention_op(4, 1, 128, 0.0625, elem_bytes=2, seq_len=256)  # -> (256, 256)
    assert len(created) == 4
    assert all(donate == () for _, _, donate in created)
    assert set(mamba_op_utils._shared_mamba_ops.keys()) == {
        ("vllm_fork_attn_mosaic", (0.0625, 128, 512, False), (16, 256), ()),
        ("vllm_fork_attn_mosaic", (0.0625, 256, 512, False), (8, 256), ()),
        ("vllm_fork_attn_mosaic", (0.0625, 128, 512, False), (8, 256), ()),
        ("vllm_fork_attn_mosaic", (0.0625, 256, 256, False), (4, 128), ()),
    }

    with pytest.raises(ValueError, match="divisible by hkv"):
        get_fork_attention_op(5, 2, 128, 0.125)
    with pytest.raises(ValueError, match="head_dim must be > 0"):
        get_fork_attention_op(4, 2, 0, 0.125)
    with pytest.raises(ValueError, match="elem_bytes must be > 0"):
        get_fork_attention_op(4, 2, 128, 0.125, elem_bytes=0)


def test_entry_assertions_op_cache_and_fake_registration(monkeypatch):
    q = jnp.zeros((512, 4, 32), dtype=jnp.bfloat16)
    k = jnp.zeros((512, 2, 32), dtype=jnp.bfloat16)
    v = jnp.zeros((512, 2, 32), dtype=jnp.bfloat16)
    ranges = jnp.zeros((4, 512), dtype=jnp.int32)

    with pytest.raises(ValueError, match="3D"):
        pallas_fork_attention_jax(
            jnp.zeros((512, 128), dtype=jnp.bfloat16),
            k,
            v,
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="k and v must be 3D"):
        pallas_fork_attention_jax(
            q,
            jnp.zeros((512, 64), dtype=jnp.bfloat16),
            v,
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="k and v must be 3D"):
        pallas_fork_attention_jax(
            q,
            k,
            jnp.zeros((512, 64), dtype=jnp.bfloat16),
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="divisible by Hkv"):
        fork_attention_ref(
            torch.zeros((16, 5, 32), dtype=torch.float32),
            torch.zeros((16, 2, 32), dtype=torch.float32),
            torch.zeros((16, 2, 32), dtype=torch.float32),
            torch.zeros((4, 16), dtype=torch.int32),
            0.125,
        )
    with pytest.raises(ValueError, match="seq_len must be > 0"):
        pallas_fork_attention_jax(
            jnp.zeros((0, 4, 32), dtype=jnp.bfloat16),
            jnp.zeros((0, 2, 32), dtype=jnp.bfloat16),
            jnp.zeros((0, 2, 32), dtype=jnp.bfloat16),
            jnp.zeros((4, 0), dtype=jnp.int32),
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="k and v must have shape"):
        pallas_fork_attention_jax(
            q,
            k,
            jnp.zeros((512, 4, 32), dtype=jnp.bfloat16),
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="share dtype"):
        pallas_fork_attention_jax(
            q,
            k.astype(jnp.float32),
            v,
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="dtype must be one of"):
        pallas_fork_attention_jax(
            q.astype(jnp.float16),
            k.astype(jnp.float16),
            v.astype(jnp.float16),
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="ranges must have shape"):
        pallas_fork_attention_jax(
            q,
            k,
            v,
            jnp.zeros((2, 512), dtype=jnp.int32),
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="ranges must have an integer dtype"):
        pallas_fork_attention_jax(
            q,
            k,
            v,
            jnp.zeros((4, 512), dtype=jnp.float32),
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="divisible by hkv"):
        pallas_fork_attention_jax(
            jnp.zeros((512, 0, 32), dtype=jnp.bfloat16),
            k,
            v,
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="head_dim must be > 0"):
        pallas_fork_attention_jax(
            jnp.zeros((512, 4, 0), dtype=jnp.bfloat16),
            jnp.zeros((512, 2, 0), dtype=jnp.bfloat16),
            jnp.zeros((512, 2, 0), dtype=jnp.bfloat16),
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="divisible by hkv"):
        pallas_fork_attention_jax(
            jnp.zeros((512, 5, 32), dtype=jnp.bfloat16),
            k,
            v,
            ranges,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="multiple of lcm"):
        pallas_fork_attention_jax(
            jnp.zeros((640, 4, 32), dtype=jnp.bfloat16),
            jnp.zeros((640, 2, 32), dtype=jnp.bfloat16),
            jnp.zeros((640, 2, 32), dtype=jnp.bfloat16),
            jnp.zeros((4, 640), dtype=jnp.int32),
            scaling=0.125,
            block_q=256,
            block_k=512,
        )

    # Verify get_fork_attention_op delegates caching & fake registration to
    # get_shared_mamba_jax_op with exact float(scaling) and donate_argnums=().
    from torch.tpu import pallas

    created: list[tuple[str, object, tuple[int, ...]]] = []
    registered_fakes: list[object] = []
    sentinel_out = torch.zeros((32, 8, 128), dtype=torch.bfloat16)

    class _FakeOp:
        def register_fake(self, fn):
            registered_fakes.append(fn)

        def __call__(self, *args):
            assert len(args) == 4
            return sentinel_out

    monkeypatch.setattr(mamba_op_utils, "_shared_mamba_ops", {})
    monkeypatch.setattr(
        pallas,
        "jax_op",
        lambda name, fn, donate_argnums=(): (
            created.append((name, fn, donate_argnums)) or _FakeOp()
        ),
    )
    exact_scale = 128**-0.5
    op1 = get_fork_attention_op(8, 2, 128, exact_scale)
    get_fork_attention_op(8, 2, 128, exact_scale)  # cache hit
    get_fork_attention_op(8, 2, 128, 0.25)
    get_fork_attention_op(8, 2, 128, exact_scale, mask_invalid_v=True)
    assert len(created) == 3
    assert all(donate == () for _, _, donate in created)
    assert (
        "vllm_fork_attn_mosaic",
        (exact_scale, DEFAULT_BLOCK_Q, DEFAULT_BLOCK_K, False),
        (8, 128),
        (),
    ) in mamba_op_utils._shared_mamba_ops
    assert (
        "vllm_fork_attn_mosaic",
        (exact_scale, DEFAULT_BLOCK_Q, DEFAULT_BLOCK_K, True),
        (8, 128),
        (),
    ) in mamba_op_utils._shared_mamba_ops
    assert len(registered_fakes) == 3
    for dt in (torch.bfloat16, torch.float32):
        fake_q = torch.empty((32, 8, 128), dtype=dt)
        fake_k = torch.empty((32, 2, 128), dtype=dt)
        fake_r = torch.empty((4, 32), dtype=torch.int32)
        fake_out = registered_fakes[0](fake_q, fake_k, fake_k, fake_r)
        assert fake_out.shape == (32, 8, 128) and fake_out.dtype == dt
    # Exercise bare-tensor donate_argnums=() invocation + arity guard on CPU.
    assert (
        op1(
            torch.empty((32, 8, 128), dtype=torch.bfloat16),
            torch.empty((32, 2, 128), dtype=torch.bfloat16),
            torch.empty((32, 2, 128), dtype=torch.bfloat16),
            torch.empty((4, 32), dtype=torch.int32),
        )
        is sentinel_out
    )
    with pytest.raises(TypeError, match="expected 4 positional operands"):
        op1(torch.empty((32, 8, 128), dtype=torch.bfloat16))

    # Unsupported non-TPU/non-CPU device raises explicitly.
    with pytest.raises(ValueError, match="supports only 'tpu' and 'cpu'"):
        fork_attention(
            torch.empty((16, 4, 32), device="meta"),
            torch.empty((16, 2, 32), device="meta"),
            torch.empty((16, 2, 32), device="meta"),
            torch.empty((4, 16), dtype=torch.int32, device="meta"),
            0.125,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("head_dim", "block_q", "block_k", "dtype", "use_prebound_op"),
    [
        # Full-tile fast path (blk_mask == 2) + default (512, 512) + D=256 (dp_reps=2).
        (256, 512, 512, torch.bfloat16, True),
        # Non-dividing tile pair (lcm=768) + D=128 (dp_reps=1, pad_d=0) + tpu_op=None.
        (128, 256, 384, torch.bfloat16, False),
        # Non-aligned head_dim (pad_d=64) + bk_reps=1 + float32 + tpu_op=None
        # (exercises fork_attention forwarding q.element_size() for fp32 on TPU).
        (192, 128, 128, torch.float32, False),
    ],
)
def test_pallas_fork_attention_tpu_parity_and_isolation(
    monkeypatch,
    head_dim: int,
    block_q: int,
    block_k: int,
    dtype: torch.dtype,
    use_prebound_op: bool,
):
    import torch_tpu  # noqa: F401

    observed_elem_bytes: list[int | None] = []
    if not use_prebound_op:
        orig_get_op = va.get_fork_attention_op

        def _spy_get_op(*args, **kwargs):
            observed_elem_bytes.append(kwargs.get("elem_bytes"))
            return orig_get_op(*args, **kwargs)

        monkeypatch.setattr(va, "get_fork_attention_op", _spy_get_op)

    torch.manual_seed(23)
    # Prefix 0 is [0..511], prefix 1 is [512..639], group 0 branches cover
    # [640..1663], so Q-block [1024..1535] guarantees full tiles (blk_mask == 2)
    # for all parametrized (block_q, block_k) pairs; total_len=3072 is a multiple
    # of lcm(512,512)=512, lcm(256,384)=768, and lcm(128,128)=128.
    total_len = 3072
    hq, hkv = 8, 2
    ranges_np, real_len, prefix_spans, branch_spans = _make_multi_group_ranges(
        prefix_lens=[512, 128],
        branches_per_prefix=[[512, 512], [64]],
        total_len=total_len,
    )
    assert real_len == 1728 < total_len
    bm_np, _ = _build_block_sparse_plan_np(ranges_np, block_q=block_q, block_k=block_k)
    assert np.any(bm_np == 2), (
        f"Expected full tile (blk_mask==2) for {block_q}x{block_k}"
    )

    # Unit-variance inputs ensure branch outputs have O(0.1..1.0) magnitude so an
    # all-zero kernel output cannot pass tolerances.
    q = torch.randn((total_len, hq, head_dim), dtype=dtype)
    k = torch.randn((total_len, hkv, head_dim), dtype=dtype)
    v = torch.randn((total_len, hkv, head_dim), dtype=dtype)
    ranges_t = torch.from_numpy(ranges_np)

    for scaling in (head_dim**-0.5, 0.125):
        ref = _dense_fork_attention_fp32(q, k, v, ranges_t, scaling)
        assert ref[branch_spans[0][0] : branch_spans[0][1]].abs().max().item() > 0.2
        op = (
            get_fork_attention_op(
                hq, hkv, head_dim, scaling, block_q=block_q, block_k=block_k
            )
            if use_prebound_op
            else None
        )
        out = (
            fork_attention(
                q.to("tpu"),
                k.to("tpu"),
                v.to("tpu"),
                ranges_t.to("tpu"),
                scaling,
                block_q=block_q,
                block_k=block_k,
                tpu_op=op,
            )
            .cpu()
            .float()
        )
        assert torch.isfinite(out[:real_len]).all()
        assert torch.equal(out[real_len:], torch.zeros_like(out[real_len:]))
        # TPU MXU default matmul precision rounds operands to BF16 even for
        # FP32 inputs, so both dtypes share the BF16 MXU + exp tolerance.
        max_err = (out[:real_len] - ref[:real_len]).abs().max().item()
        assert max_err < 2e-2, f"max_err={max_err} >= 0.02"
        b0_s, b0_e = branch_spans[0]
        rel_err = (
            (out[b0_s:b0_e] - ref[b0_s:b0_e]).norm() / ref[b0_s:b0_e].norm()
        ).item()
        assert rel_err < 3e-2, f"rel_err={rel_err} >= 0.03"

    if not use_prebound_op:
        assert observed_elem_bytes == [q.element_size(), q.element_size()]

    # Sibling + finite tail-padding isolation on default mask_invalid_v=False.
    scaling = head_dim**-0.5
    op = get_fork_attention_op(
        hq, hkv, head_dim, scaling, block_q=block_q, block_k=block_k
    )
    base = fork_attention(
        q.to("tpu"),
        k.to("tpu"),
        v.to("tpu"),
        ranges_t.to("tpu"),
        scaling,
        block_q=block_q,
        block_k=block_k,
        tpu_op=op,
    ).cpu()
    k_mut, v_mut = k.clone(), v.clone()
    b1_s, b1_e = branch_spans[1]
    k_mut[b1_s:b1_e] = 10.0
    v_mut[b1_s:b1_e] = -10.0
    k_mut[real_len:] = 20.0
    v_mut[real_len:] = -20.0
    mut = fork_attention(
        q.to("tpu"),
        k_mut.to("tpu"),
        v_mut.to("tpu"),
        ranges_t.to("tpu"),
        scaling,
        block_q=block_q,
        block_k=block_k,
        tpu_op=op,
    ).cpu()
    p0_s, p0_e = prefix_spans[0]
    b0_s, b0_e = branch_spans[0]
    b2_s, b2_e = branch_spans[2]  # [1664, 1728): shares K-block with [1728, 3072)
    assert torch.equal(mut[p0_s:p0_e], base[p0_s:p0_e])
    assert torch.equal(mut[b0_s:b0_e], base[b0_s:b0_e])
    assert torch.equal(mut[b2_s:b2_e], base[b2_s:b2_e])
    assert torch.isfinite(mut[:real_len]).all()
    # Must-fail control: perturbed sibling b1 actually changed.
    assert (mut[b1_s:b1_e].float() - base[b1_s:b1_e].float()).abs().max().item() > 1.0

    # Explicit mask_invalid_v=True additionally isolates NaN in tail V slots.
    v_nan = v.clone()
    v_nan[real_len:] = float("nan")
    op_nan = (
        get_fork_attention_op(
            hq,
            hkv,
            head_dim,
            scaling,
            block_q=block_q,
            block_k=block_k,
            mask_invalid_v=True,
        )
        if use_prebound_op
        else None
    )
    mut_nan = fork_attention(
        q.to("tpu"),
        k_mut.to("tpu"),
        v_nan.to("tpu"),
        ranges_t.to("tpu"),
        scaling,
        block_q=block_q,
        block_k=block_k,
        mask_invalid_v=True,
        tpu_op=op_nan,
    ).cpu()
    assert torch.equal(mut_nan[b2_s:b2_e], base[b2_s:b2_e])
    assert torch.isfinite(mut_nan[:real_len]).all()


@pytest.mark.tpu_test
def test_pallas_fork_attention_tpu_torch_compile_fullgraph():
    import torch_tpu  # noqa: F401

    torch.manual_seed(29)
    total_len, hq, hkv, head_dim = 512, 8, 2, 128
    scaling = head_dim**-0.5
    ranges_np, real_len, _, _ = _make_multi_group_ranges(
        prefix_lens=[256], branches_per_prefix=[[64, 64]], total_len=total_len
    )
    q = torch.randn((total_len, hq, head_dim), dtype=torch.bfloat16)
    k = torch.randn((total_len, hkv, head_dim), dtype=torch.bfloat16)
    v = torch.randn((total_len, hkv, head_dim), dtype=torch.bfloat16)
    ranges_t = torch.from_numpy(ranges_np)
    op = get_fork_attention_op(hq, hkv, head_dim, scaling)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _fn(qt, kt, vt, rt):
        return fork_attention(qt, kt, vt, rt, scaling, tpu_op=op)

    out = _fn(q.to("tpu"), k.to("tpu"), v.to("tpu"), ranges_t.to("tpu")).cpu().float()
    ref = _dense_fork_attention_fp32(q, k, v, ranges_t, scaling)
    assert out.shape == (total_len, hq, head_dim)
    assert (out[:real_len] - ref[:real_len]).abs().max().item() < 2e-2

    # Zeroing branch ranges dynamically proves the compiled TPU op derives the
    # block-sparse plan from live ranges without recompiling.
    ranges_mod = ranges_np.copy()
    ranges_mod[:, 256:] = 0
    out_mod = (
        _fn(
            q.to("tpu"),
            k.to("tpu"),
            v.to("tpu"),
            torch.from_numpy(ranges_mod).to("tpu"),
        )
        .cpu()
        .float()
    )
    assert torch.equal(out_mod[256:], torch.zeros_like(out_mod[256:]))
    assert out[256:real_len].abs().max().item() > 0.1
    assert torch.equal(out_mod[:256], out[:256])

    # seq_len=256 with default block_q=None, block_k=None, tpu_op=None must
    # select (256, 256) automatically instead of crashing with lcm=512 mismatch.
    r256_np, real256, _, _ = _make_multi_group_ranges(
        prefix_lens=[128], branches_per_prefix=[[32, 32]], total_len=256
    )
    q256 = torch.randn((256, hq, head_dim), dtype=torch.bfloat16)
    k256 = torch.randn((256, hkv, head_dim), dtype=torch.bfloat16)
    v256 = torch.randn((256, hkv, head_dim), dtype=torch.bfloat16)
    r256_t = torch.from_numpy(r256_np)
    out256 = (
        fork_attention(
            q256.to("tpu"), k256.to("tpu"), v256.to("tpu"), r256_t.to("tpu"), scaling
        )
        .cpu()
        .float()
    )
    ref256 = _dense_fork_attention_fp32(q256, k256, v256, r256_t, scaling)
    assert (out256[:real256] - ref256[:real256]).abs().max().item() < 2e-2
