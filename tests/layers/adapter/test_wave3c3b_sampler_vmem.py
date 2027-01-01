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
"""Unit, deviceless TPU7x AOT, and TPU tests for Wave 3C-3b sampler VMEM."""

from __future__ import annotations

import functools
import sys
import types
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import bonus_vmem, topp_vmem
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample import top_k_top_p


def _tpu7x_mesh(monkeypatch):
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:
        pytest.skip(f"no deviceless tpu7x topology: {e}")
        raise AssertionError("unreachable") from e
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    return topo, Mesh(np.array(topo.devices), ("x",))


def test_sampler_vmem_env_defaults(monkeypatch):
    for name in (
        "TPU_SAMPLER_TOPP_BF16_COARSE",
        "TPU_SAMPLER_TOPP_VMEM_KERNEL",
        "TPU_SAMPLER_BONUS_VMEM_KERNEL",
    ):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is False


def test_float32_bsearch_low_bits_16_signed_boundaries():
    """`_float32_bsearch(..., low_bits=16)` matches `low_bits=0` bit-for-bit
    on both `>=` and `>` predicates across negative, zero, positive, and
    extreme bfloat16 cutoffs (directly exercising `current_bits < 0` with
    `predicate(current_bits | mask_t) == True`)."""
    cutoffs = torch.tensor(
        [-3.38953139e38, -10.5, -2.0, -0.00390625, -0.0, 0.0, 0.5, 3.25, 3.38953139e38],
        dtype=torch.bfloat16,
    ).float()
    for pred in (lambda x: x >= cutoffs, lambda x: x > cutoffs):
        ref = top_k_top_p._float32_bsearch(cutoffs.shape, pred, cutoffs.device, 0)
        got = top_k_top_p._float32_bsearch(cutoffs.shape, pred, cutoffs.device, 16)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


def test_bf16_coarse_call_count_and_topp_parity(monkeypatch):
    """`TPU_SAMPLER_TOPP_BF16_COARSE=1` matches 32-step search bit-for-bit on
    bf16 and uses 17 predicate evaluations instead of 32."""
    torch.manual_seed(11)
    logits = (torch.randn(8, 1024) * 3.0).bfloat16()
    logits[0, :64] = logits[0].max()  # ties
    logits[1] = 0.0  # flat
    p = torch.tensor(
        [[0.9], [0.5], [0.95], [1.0], [0.0], [1.5], [float("nan")], [0.01]]
    )

    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_LOGIT_SEARCH", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_ROW_CHUNK", "0")

    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "0")
    ref = top_k_top_p.topp_mask(logits, p)
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    got = top_k_top_p.topp_mask(logits, p)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))

    probs = torch.softmax(logits, dim=-1)
    zero = torch.zeros_like(probs)
    p_1d = p.squeeze(-1)

    def make_pred(calls: list[int]):
        def pred(thr: torch.Tensor) -> torch.Tensor:
            calls.append(1)
            mass = torch.sum(
                torch.where(probs >= thr.unsqueeze(-1), probs, zero), dim=-1
            )
            return mass < p_1d

        return pred

    calls_32: list[int] = []
    thr_32 = top_k_top_p._float32_bsearch(
        probs.shape[:-1], make_pred(calls_32), probs.device, 0
    )
    calls_16: list[int] = []
    thr_16 = top_k_top_p._float32_bsearch(
        probs.shape[:-1],
        make_pred(calls_16),
        probs.device,
        top_k_top_p._bf16_low_bits(probs),
    )
    assert len(calls_32) == 32
    assert len(calls_16) == 17
    assert torch.equal(thr_16.view(torch.int32), thr_32.view(torch.int32))


def test_topk_bf16_coarse_parity_all_signs(monkeypatch):
    """`TPU_SAMPLER_TOPP_BF16_COARSE=1` matches 32-step `topk_mask` bit-for-bit
    for positive, negative, zero, and tied bfloat16 logits."""
    torch.manual_seed(17)
    rows = [
        (torch.randn(512) * 3.0 + 10.0),
        (torch.randn(512) * 3.0 - 10.0),
        (torch.randn(512) * 3.0),
        torch.zeros(512),
    ]
    logits = torch.stack(rows).bfloat16()
    logits[0, :12] = torch.tensor(12.5, dtype=torch.bfloat16)
    logits[1, :12] = torch.tensor(-6.25, dtype=torch.bfloat16)
    k = torch.tensor([[1], [5], [20], [512]], dtype=torch.int32)

    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "0")
    ref = top_k_top_p.topk_mask(logits, k)
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    got = top_k_top_p.topk_mask(logits, k)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


def test_rows_threshold_dispatch_and_logit_search_coexistence(monkeypatch):
    """Verify `_rows_threshold` dispatch priority and f32 verify coexistence."""
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_LOGIT_SEARCH", "1")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "3")
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)

    vmem_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    monkeypatch.setattr(
        top_k_top_p,
        "_topp_vmem_op",
        lambda pr, pp: (
            vmem_calls.append((tuple(pr.shape), pr.dtype)),
            torch.zeros(pr.shape[0], dtype=torch.float32),
        )[1],
    )

    for r in (1, 2, 8, 16, 32):
        assert topp_vmem.xla_order_known(r, 200064)
    assert not topp_vmem.xla_order_known(4, 200064)
    assert not topp_vmem.xla_order_known(24, 200064)
    assert not topp_vmem.xla_order_known(64, 200064)
    assert not topp_vmem.xla_order_known(8, 128000)

    def _fake_probs(rows: int, vocab: int, dtype: torch.dtype, dev: str = "tpu"):
        return SimpleNamespace(
            device=SimpleNamespace(type=dev),
            dim=lambda: 2,
            dtype=dtype,
            shape=(rows, vocab),
        )

    assert top_k_top_p._topp_vmem_applies(_fake_probs(8, 200064, torch.bfloat16))
    assert not top_k_top_p._topp_vmem_applies(_fake_probs(8, 200064, torch.float32))
    assert not top_k_top_p._topp_vmem_applies(_fake_probs(4, 200064, torch.bfloat16))
    assert not top_k_top_p._topp_vmem_applies(_fake_probs(8, 128000, torch.bfloat16))
    assert not top_k_top_p._topp_vmem_applies(
        _fake_probs(8, 200064, torch.bfloat16, dev="cpu")
    )
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "0")
    assert not top_k_top_p._topp_vmem_applies(_fake_probs(8, 200064, torch.bfloat16))
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")

    probs_bf16 = torch.softmax(torch.randn(2, 128).bfloat16(), dim=-1)
    p = torch.tensor([0.9, 0.8], dtype=torch.float32)
    monkeypatch.setattr(
        top_k_top_p,
        "_topp_vmem_applies",
        lambda pr: pr.dtype == torch.bfloat16,
    )
    thr = top_k_top_p._rows_threshold(probs_bf16, p)
    assert thr.shape == (2,)
    assert vmem_calls == [((2, 128), torch.bfloat16)]

    # f32 verify probs with bf16 order bypass vmem -> _logit_threshold.
    order = (torch.randn(4, 256) * 2.0).bfloat16()
    probs_f32 = torch.softmax(order.float(), dim=-1)
    p4 = torch.full((4,), 0.9, dtype=torch.float32)
    logit_calls: list[int] = []
    real_logit_thr = top_k_top_p._logit_threshold

    def spy_logit_thr(*args):
        logit_calls.append(1)
        return real_logit_thr(*args)

    monkeypatch.setattr(top_k_top_p, "_logit_threshold", spy_logit_thr)
    top_k_top_p._rows_threshold(probs_f32, p4, order=order)
    assert logit_calls == [1]
    assert len(vmem_calls) == 1


def test_topp_vmem_spec_search_and_interpret_parity(monkeypatch):
    """`topp_vmem.spec_search` and `vmem_threshold(..., interpret=True)` match
    reference search bit-for-bit on both 1-row (with 5 padded slab tail rows)
    and 2-row (with unequal windows 6 + 5) bf16 distributions."""
    rng = np.random.default_rng(19)
    probs = jnp.asarray(rng.uniform(0.0, 0.05, size=(2, 256)), jnp.bfloat16)
    p_arr = jnp.asarray([0.8, 0.4], jnp.float32)
    ref_thr = topp_vmem.search(
        (2,), lambda t: topp_vmem.xla_mass(probs, t).astype(jnp.float32) < p_arr
    )
    spec_thr = topp_vmem.spec_search(
        (2,),
        lambda ts: [
            topp_vmem.xla_mass(probs, t).astype(jnp.float32) < p_arr for t in ts
        ],
        depth=3,
    )
    np.testing.assert_array_equal(
        np.asarray(spec_thr).view(np.int32), np.asarray(ref_thr).view(np.int32)
    )

    # Non-aligned vocab=1408 (11 tiles of 128 -> slab_rows=16 with 5 tail rows,
    # and win=6 -> unequal windows 6 + 5 exercising the `longer` tail loop).
    vocab = 1408
    monkeypatch.setitem(topp_vmem._ONE_ROW_TILES, vocab, 2)
    monkeypatch.setitem(topp_vmem._WINDOW_TILES, 2, 6)
    monkeypatch.setattr(
        topp_vmem,
        "window_tiles",
        lambda rows, v: 6 if (rows == 2 and v == vocab) else None,
    )

    # 1-row interpret parity against model_mass_1row_np (using jnp.sum lane sum).
    probs1 = jnp.asarray(rng.uniform(0.0, 0.002, size=(1, vocab)), jnp.bfloat16)
    p1 = jnp.asarray([0.75], jnp.float32)
    got1 = topp_vmem.vmem_threshold(probs1, p1, interpret=True)
    ref1 = topp_vmem.search(
        (1,),
        lambda t: (
            jnp.asarray(
                [
                    topp_vmem.model_mass_1row_np(
                        np.where(
                            np.asarray(probs1[0], np.float32) >= float(t[0]),
                            np.asarray(probs1[0], np.float32),
                            0.0,
                        ),
                        lane_sum=lambda r: float(jnp.sum(jnp.asarray(r, jnp.float32))),
                    )
                ],
                jnp.float32,
            )
            < p1
        ),
    )
    np.testing.assert_array_equal(
        np.asarray(got1).view(np.int32), np.asarray(ref1).view(np.int32)
    )

    # 2-row interpret parity against model_mass_np with unequal windows (6 + 5).
    probs2 = jnp.asarray(rng.uniform(0.0, 0.002, size=(2, vocab)), jnp.bfloat16)
    p2 = jnp.asarray([0.85, 0.5], jnp.float32)
    got2 = topp_vmem.vmem_threshold(probs2, p2, interpret=True)
    ref2 = topp_vmem.search(
        (2,),
        lambda t: (
            jnp.asarray(
                topp_vmem.model_mass_np(
                    np.where(
                        np.asarray(probs2, np.float32)
                        >= np.asarray(t, np.float32)[:, None],
                        np.asarray(probs2, np.float32),
                        0.0,
                    ),
                    win=6,
                ),
                jnp.float32,
            )
            < p2
        ),
    )
    np.testing.assert_array_equal(
        np.asarray(got2).view(np.int32), np.asarray(ref2).view(np.int32)
    )


def test_bonus_vmem_keyed_uniform_matches_rejection_sampler():
    """`bonus_vmem.keyed_uniform` is bit-identical to `rs.keyed_uniform`."""
    vocab = 512
    keys = torch.tensor([17, 4096, -7], dtype=torch.int32)
    want = rs.keyed_uniform(keys, vocab)
    ids = jnp.arange(vocab, dtype=jnp.int32)[None, :]
    got = np.asarray(bonus_vmem.keyed_uniform(ids, jnp.asarray(keys.numpy())[:, None]))
    np.testing.assert_array_equal(got.view(np.int32), want.numpy().view(np.int32))


def test_bonus_vmem_order_key_canonicalizes_neg_zero(monkeypatch):
    """`bonus_vmem._order_key` treats `-0.0 == +0.0` even under `jax.jit`
    (where XLA algebraic simplification eliminates `v + 0.0`), so greedy ties
    between `-0.0` and `+0.0` pick index 0 just like `torch.argmax`."""
    jitted = jax.jit(bonus_vmem._order_key)
    keys = np.asarray(
        jitted(jnp.asarray([-0.0, 0.0, -1e-45, float("-inf"), float("inf"), np.nan]))
    )
    assert keys[0] == keys[1] == 0
    assert keys[2] < keys[0]
    assert keys[3] < keys[2]
    assert keys[4] > keys[1]
    assert keys[5] > keys[4]

    # End-to-end bonus_sample check on greedy [-0.0]*100 + [0.0]*(vocab - 100).
    vocab = 1408
    monkeypatch.setitem(topp_vmem._ONE_ROW_TILES, vocab, 2)
    logits = torch.zeros((1, vocab), dtype=torch.bfloat16)
    logits[0, :100] = torch.tensor(-0.0, dtype=torch.bfloat16)
    temps = torch.zeros((1, 1), dtype=torch.bfloat16)
    top_p = torch.tensor([[0.9]], dtype=torch.float32)
    top_k = torch.zeros((1, 1), dtype=torch.int32)
    keys_t = torch.tensor([7], dtype=torch.int32)
    want = rs.sample_bonus(
        logits,
        temps,
        rs.keyed_uniform(keys_t, vocab),
        top_k,
        top_p,
        topk_candidates=0,
        apply_topk_topp=True,
        apply_top_k=False,
    ).view(-1)
    assert int(want[0]) == 0

    slab = np.zeros((1, 16, 128), dtype=np.float32)
    slab[0, : vocab // 128, :] = logits.float().numpy().reshape(vocab // 128, 128)
    slab_j = jnp.asarray(slab).astype(jnp.bfloat16)
    fscal = jnp.asarray([[1.0, 0.9, 0.0, 1.0 / vocab]], dtype=jnp.float32)
    iscal = jnp.asarray([[7, 1, 1]], dtype=jnp.int32)
    got = np.asarray(
        bonus_vmem.bonus_sample(slab_j, fscal, iscal, vocab=vocab, interpret=True)
    )
    assert int(got[0]) == 0


def _install_topp_vmem_interpret(monkeypatch, vocab: int) -> None:
    """Back `top_k_top_p`'s `topp_mask` with `topp_vmem.vmem_threshold(...,
    interpret=True)` so CPU reference `sample_bonus` uses TPU v7x's bf16
    reduce order (matching `bonus_vmem`'s exact contract)."""
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)
    monkeypatch.setattr(
        top_k_top_p,
        "_topp_vmem_op",
        lambda pr, pp: torch.from_numpy(
            np.asarray(
                topp_vmem.vmem_threshold(
                    jnp.asarray(pr.float().numpy()).astype(jnp.bfloat16),
                    jnp.asarray(pp.float().numpy()),
                    interpret=True,
                )
            ).copy()
        ),
    )
    monkeypatch.setattr(
        top_k_top_p,
        "_topp_vmem_applies",
        lambda pr: pr.dtype == torch.bfloat16 and pr.shape[-1] == vocab,
    )


@pytest.mark.parametrize("n_rows", [1, 2])
@pytest.mark.parametrize(
    "case",
    ["topp_lt1", "topp_eq1", "greedy"],
)
def test_bonus_vmem_kernel_matches_sample_bonus(monkeypatch, n_rows, case):
    """`bonus_vmem.bonus_sample(..., interpret=True)` matches `rs.sample_bonus`
    bit-for-bit on non-aligned vocab=1408 (5 padded slab tail rows, unequal
    windows 6 + 5) across greedy, top-p=1.0, and top-p<1.0 rows."""
    vocab = 1408  # 11 * 128 -> slab_rows=16 (5 tail rows), win=6 (6 + 5)
    monkeypatch.setitem(topp_vmem._ONE_ROW_TILES, vocab, 2)
    monkeypatch.setitem(topp_vmem._WINDOW_TILES, 2, 6)
    monkeypatch.setattr(
        topp_vmem,
        "window_tiles",
        lambda rows, v: 6 if (rows == 2 and v == vocab) else None,
    )

    case_idx = ("topp_lt1", "topp_eq1", "greedy").index(case)
    torch.manual_seed(42 + n_rows + case_idx * 10)
    logits = (torch.randn(n_rows, vocab) * 3.0).bfloat16()
    if case == "greedy":
        temps = torch.tensor([0.0, 0.7][:n_rows], dtype=torch.bfloat16).view(n_rows, 1)
        top_p = torch.tensor([0.9, 0.85][:n_rows], dtype=torch.float32).view(n_rows, 1)
    elif case == "topp_eq1":
        temps = torch.tensor([0.8, 0.9][:n_rows], dtype=torch.bfloat16).view(n_rows, 1)
        top_p = torch.tensor([1.0, 0.85][:n_rows], dtype=torch.float32).view(n_rows, 1)
    else:
        temps = torch.tensor([0.7, 0.0][:n_rows], dtype=torch.bfloat16).view(n_rows, 1)
        top_p = torch.tensor([0.85, 0.9][:n_rows], dtype=torch.float32).view(n_rows, 1)
    top_k = torch.zeros((n_rows, 1), dtype=torch.int32)
    keys = torch.tensor([123, 456][:n_rows], dtype=torch.int32)

    u = rs.keyed_uniform(keys, vocab)
    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    _install_topp_vmem_interpret(monkeypatch, vocab)
    want = rs.sample_bonus(
        logits,
        temps,
        u,
        top_k,
        top_p,
        topk_candidates=0,
        apply_topk_topp=True,
        apply_top_k=False,
    ).view(-1)

    safe_t = torch.where(temps == 0.0, 1.0, temps)
    scaled = logits / safe_t
    row_max = scaled.amax(dim=-1, keepdim=True).float()
    exp_sum = torch.exp(scaled.float() - row_max).sum(dim=-1, keepdim=True)
    inv_sum = 1.0 / exp_sum
    is_greedy = (temps <= 1e-5).to(torch.int32)
    use_tp = (top_p < 1.0).to(torch.int32)

    tiles = vocab // 128
    padded = torch.nn.functional.pad(
        logits.reshape(n_rows, tiles, 128),
        (0, 0, 0, bonus_vmem.slab_rows(vocab) - tiles),
    )
    # Put huge values in padded tail rows to prove `ids < vocab` masks them.
    padded[:, tiles:, :] = 1e4
    slab = jnp.asarray(padded.float().numpy()).astype(jnp.bfloat16)
    fscal = jnp.asarray(
        torch.cat([safe_t.float(), top_p.float(), row_max, inv_sum], dim=1).numpy()
    )
    iscal = jnp.asarray(
        torch.cat([keys.view(n_rows, 1), is_greedy, use_tp], dim=1).numpy()
    )
    got = torch.from_numpy(
        np.asarray(
            bonus_vmem.bonus_sample(slab, fscal, iscal, vocab=vocab, interpret=True)
        ).copy()
    ).to(torch.int64)
    assert torch.equal(got, want)


def test_bonus_vmem_applies_negative_controls(monkeypatch):
    """`_bonus_vmem_applies` rejects unarmed op, active `_topp_threshold_op`,
    CPU tensors, non-bf16 logits/temps, wrong vocab, `apply_topk_topp=False`,
    `apply_top_k=True`, `topk_candidates > 0`, and `rows > 2`."""
    monkeypatch.setattr(rs, "_bonus_vmem_op", object())
    monkeypatch.setattr(rs, "_bonus_vmem_vocab", 200064)
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)

    cpu_logits = torch.empty((1, 200064), dtype=torch.bfloat16)
    temps = torch.ones((1, 1), dtype=torch.bfloat16)
    assert not rs._bonus_vmem_applies(cpu_logits, temps, 0, True, False)

    def _fake_tpu(rows: int, vocab: int = 200064, dtype=torch.bfloat16, ndim: int = 2):
        return SimpleNamespace(
            device=SimpleNamespace(type="tpu"),
            dim=lambda: ndim,
            dtype=dtype,
            shape=(rows, vocab),
        )

    assert rs._bonus_vmem_applies(_fake_tpu(1), temps, 0, True, False)
    assert rs._bonus_vmem_applies(_fake_tpu(2), temps, 0, True, False)
    assert not rs._bonus_vmem_applies(_fake_tpu(2), temps, 0, False, False)
    assert not rs._bonus_vmem_applies(_fake_tpu(2), temps, 0, True, True)
    assert not rs._bonus_vmem_applies(_fake_tpu(2), temps, 64, True, False)
    assert not rs._bonus_vmem_applies(_fake_tpu(2), temps.float(), 0, True, False)
    assert not rs._bonus_vmem_applies(
        _fake_tpu(2, dtype=torch.float32), temps, 0, True, False
    )
    assert not rs._bonus_vmem_applies(_fake_tpu(2, vocab=128000), temps, 0, True, False)
    assert not rs._bonus_vmem_applies(_fake_tpu(2, ndim=3), temps, 0, True, False)
    assert not rs._bonus_vmem_applies(_fake_tpu(4), temps, 0, True, False)
    assert not rs._bonus_vmem_applies(_fake_tpu(8), temps, 0, True, False)

    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", object())
    assert not rs._bonus_vmem_applies(_fake_tpu(2), temps, 0, True, False)
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)

    monkeypatch.setattr(rs, "_bonus_vmem_op", None)
    assert not rs._bonus_vmem_applies(_fake_tpu(1), temps, 0, True, False)


def test_arm_topp_and_bonus_vmem_gating(monkeypatch):
    """Verify `arm_topp_vmem_kernel` and `arm_bonus_vmem_kernel` flag, chip,
    and `one_row_tiles(vocab) is None` gates (with `_bonus_vmem_op = None`)."""
    monkeypatch.setattr(top_k_top_p, "_topp_vmem_op", None)
    monkeypatch.setattr(rs, "_bonus_vmem_op", None)
    monkeypatch.setattr(rs, "_bonus_vmem_vocab", 0)

    # Provide stub `torch_tpu._internal.pallas` if absent in CPU test env.
    if "torch_tpu._internal" not in sys.modules:
        fake_pallas = types.SimpleNamespace(
            jax_op=lambda name, fn: SimpleNamespace(register_fake=lambda f: None)
        )
        fake_internal = types.ModuleType("torch_tpu._internal")
        fake_internal.pallas = fake_pallas  # type: ignore[attr-defined]
        fake_root = types.ModuleType("torch_tpu")
        fake_root._internal = fake_internal  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch_tpu", fake_root)
        monkeypatch.setitem(sys.modules, "torch_tpu._internal", fake_internal)

    # topp_vmem requires BOTH TPU_SAMPLER_TOPP_VMEM_KERNEL and BF16_COARSE
    # (isolate from chip gate by mocking v7x chip True first).
    monkeypatch.setattr(topp_vmem, "is_supported_tpu_chip", lambda: True)
    monkeypatch.setenv("TPU_SAMPLER_TOPP_VMEM_KERNEL", "1")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "0")
    assert top_k_top_p.arm_topp_vmem_kernel() is False

    # bonus_vmem requires arm_topp_vmem_kernel() to succeed.
    monkeypatch.setenv("TPU_SAMPLER_BONUS_VMEM_KERNEL", "1")
    assert rs.arm_bonus_vmem_kernel(200064) is False

    # Non-v7x chip must be rejected even when both flags are enabled.
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    monkeypatch.setattr(topp_vmem, "is_supported_tpu_chip", lambda: False)
    assert top_k_top_p.arm_topp_vmem_kernel() is False
    assert rs.arm_bonus_vmem_kernel(200064) is False

    # With topp_vmem armed and _bonus_vmem_op=None, unknown vocab hits the
    # `one_row_tiles(vocab) is None` path and leaves _bonus_vmem_op unset.
    monkeypatch.setattr(topp_vmem, "is_supported_tpu_chip", lambda: True)
    monkeypatch.setattr(top_k_top_p, "_topp_vmem_op", object())
    assert rs.arm_bonus_vmem_kernel(128000) is False
    assert rs._bonus_vmem_op is None

    # Armed for 200064: idempotent on 200064, returns False on mismatched vocab.
    monkeypatch.setattr(rs, "_bonus_vmem_op", object())
    monkeypatch.setattr(rs, "_bonus_vmem_vocab", 200064)
    assert rs.arm_bonus_vmem_kernel(200064) is True
    assert rs.arm_bonus_vmem_kernel(128000) is False


@pytest.mark.parametrize("block_mode", [False, True])
@pytest.mark.parametrize("rows_scoped", [False, True])
def test_keyed_verify_routes_to_bonus_vmem(monkeypatch, block_mode, rows_scoped):
    """`_random_rejection_sample_keyed_impl` dispatches bonus sampling through
    `sample_bonus_vmem` across standard, `block_mode=True`, and
    `rows_scoped=True` (`bonus_row0 = row_split_rank * per_rank`) paths."""
    vocab = 1408
    monkeypatch.setitem(topp_vmem._ONE_ROW_TILES, vocab, 2)
    monkeypatch.setitem(topp_vmem._WINDOW_TILES, 2, 6)
    monkeypatch.setattr(
        topp_vmem,
        "window_tiles",
        lambda rows, v: 6 if (rows == 2 and v == vocab) else None,
    )

    tp = 2 if rows_scoped else 1
    per_rank_reqs = 2
    reqs = per_rank_reqs * tp
    k = 3
    torch.manual_seed(99 + int(block_mode) + 2 * int(rows_scoped))
    tl_full = (torch.randn(reqs * k, vocab) * 2.0).bfloat16()
    bl_full = (torch.randn(reqs, vocab) * 2.0).bfloat16()
    draft = torch.randint(0, vocab, (reqs * k,), dtype=torch.int64)
    nd = torch.full((reqs,), k, dtype=torch.int32)
    seg = torch.arange(reqs).repeat_interleave(k)
    grp = torch.arange(k).repeat(reqs).to(torch.int32)
    temps = torch.tensor([[0.8], [0.0]] * tp, dtype=torch.bfloat16)
    top_k = torch.zeros((reqs, 1), dtype=torch.int32)
    top_p = torch.tensor([[0.9], [0.95]] * tp, dtype=torch.float32)
    counter = torch.tensor(7, dtype=torch.int32)
    draft_probs_full = (
        torch.softmax(tl_full.float(), dim=-1).bfloat16() if block_mode else None
    )

    rank = 1 if rows_scoped else 0
    rank_t = torch.tensor(rank, dtype=torch.int32) if rows_scoped else None
    tl = tl_full[rank * per_rank_reqs * k : (rank + 1) * per_rank_reqs * k]
    bl = bl_full[rank * per_rank_reqs : (rank + 1) * per_rank_reqs]
    dp = (
        None
        if draft_probs_full is None
        else (
            draft_probs_full[rank * per_rank_reqs * k : (rank + 1) * per_rank_reqs * k]
            if rows_scoped
            else draft_probs_full
        )
    )

    if rows_scoped:
        from vllm_torchtpu.distributed import pallas_all_reduce

        # Stub tp_all_gather for rank=1 so CPU test exercises rows_scoped=True
        # bonus key offset (`bonus_row0 = rank * per_rank`) directly.
        monkeypatch.setattr(
            pallas_all_reduce,
            "tp_all_gather",
            lambda x, dim=0: torch.cat([x, x], dim=dim),
        )

    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    _install_topp_vmem_interpret(monkeypatch, vocab)

    call_kw = dict(
        row_split_rank=rank_t,
        row_split_tp=tp,
        rows_scoped=rows_scoped,
        draft_probs=dp,
        draft_probs_split=bool(rows_scoped and block_mode),
        block_mode=block_mode,
    )

    # Reference without bonus_vmem.
    monkeypatch.setattr(rs, "_bonus_vmem_op", None)
    want_out, want_ctr = rs._random_rejection_sample_keyed_impl(
        draft,
        tl,
        bl,
        nd,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        counter,
        None,
        False,
        0,
        True,
        False,
        **call_kw,
    )

    # With bonus_vmem backed by interpret=True.
    vmem_keys: list[list[int]] = []

    def _fake_bonus_op(slab, fscal, iscal):
        vmem_keys.append(iscal[:, 0].tolist())
        out = bonus_vmem.bonus_sample(
            jnp.asarray(slab.float().numpy()).astype(jnp.bfloat16),
            jnp.asarray(fscal.numpy()),
            jnp.asarray(iscal.numpy()),
            vocab=vocab,
            interpret=True,
        )
        return torch.from_numpy(np.asarray(out).copy())

    monkeypatch.setattr(rs, "_bonus_vmem_op", _fake_bonus_op)
    monkeypatch.setattr(rs, "_bonus_vmem_vocab", vocab)
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)
    monkeypatch.setattr(
        rs,
        "_bonus_vmem_applies",
        lambda logits, t, tc, atp, atk: (
            logits.dtype == torch.bfloat16
            and t.dtype == torch.bfloat16
            and tc == 0
            and atp
            and not atk
            and bonus_vmem.order_known(logits.shape[0], logits.shape[-1])
        ),
    )

    got_out, got_ctr = rs._random_rejection_sample_keyed_impl(
        draft,
        tl,
        bl,
        nd,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        counter,
        None,
        False,
        0,
        True,
        False,
        **call_kw,
    )
    expected_keys = rs.stream_keys(
        counter, per_rank_reqs, rs.STREAM_BONUS, rank * per_rank_reqs
    ).tolist()
    assert vmem_keys == [expected_keys]
    assert torch.equal(got_out, want_out)
    assert torch.equal(got_ctr, want_ctr)


@pytest.mark.parametrize("rows", list(topp_vmem.SERVE_ROWS))
def test_topp_vmem_tpu7x_aot(monkeypatch, rows):
    """Deviceless TPU7x Mosaic AOT compile of `topp_vmem.vmem_threshold` for
    every MiniMax-M3.1 served row bucket at vocab=200064."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo, mesh = _tpu7x_mesh(monkeypatch)
    vocab = 200064
    n_dev = len(topo.devices)
    sh = NamedSharding(mesh, P("x"))
    args = (
        jax.ShapeDtypeStruct((n_dev * rows, vocab), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * rows,), jnp.float32, sharding=sh),
    )

    fn = jax.jit(
        jax.shard_map(
            lambda pr, pp: topp_vmem.vmem_threshold(pr, pp),
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    compiled = fn.lower(*args).compile()
    assert compiled is not None


@pytest.mark.parametrize("rows", [1, 2])
def test_bonus_vmem_tpu7x_aot(monkeypatch, rows):
    """Deviceless TPU7x Mosaic AOT compile of `bonus_vmem.bonus_sample` for
    rows=1 and rows=2 at vocab=200064."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo, mesh = _tpu7x_mesh(monkeypatch)
    vocab = 200064
    srows = bonus_vmem.slab_rows(vocab)
    n_dev = len(topo.devices)
    sh = NamedSharding(mesh, P("x"))
    args = (
        jax.ShapeDtypeStruct(
            (n_dev * rows, srows, bonus_vmem.LANES), jnp.bfloat16, sharding=sh
        ),
        jax.ShapeDtypeStruct((n_dev * rows, 4), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * rows, 3), jnp.int32, sharding=sh),
    )

    fn = jax.jit(
        jax.shard_map(
            functools.partial(bonus_vmem.bonus_sample, vocab=vocab),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    compiled = fn.lower(*args).compile()
    assert compiled is not None


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [1, 2, 8])
def test_sampler_vmem_tpu_v7x_bit_exact_parity(monkeypatch, rows):
    """On real TPU v7x hardware, compiled `topp_vmem` and `bonus_vmem` match
    compiled XLA `topp_mask` and `sample_bonus` bit-for-bit at vocab=200064."""
    if not topp_vmem.is_supported_tpu_chip():
        pytest.skip("requires TPU v7x hardware")
    vocab = 200064
    device = torch.device("tpu")
    torch.manual_seed(123 + rows)
    logits = (torch.randn(rows, vocab) * 3.0).to(torch.bfloat16).to(device)
    top_p = torch.full((rows, 1), 0.9, dtype=torch.float32, device=device)

    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_LOGIT_SEARCH", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_ROW_CHUNK", "0")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_VMEM_KERNEL", "1")
    monkeypatch.setattr(top_k_top_p, "_topp_threshold_op", None)
    monkeypatch.setattr(top_k_top_p, "_topp_vmem_op", None)

    if rows == 1:
        # 1-row `topp_vmem` matches XLA's 1-D bf16[200064] T(1024) reduce order.
        probs_j = jax.nn.softmax(
            jnp.asarray(logits[0].cpu().float().numpy(), jnp.bfloat16)
        )
        p_j = jnp.asarray([0.9], jnp.float32)

        def _xla_1d_search(pr1d: jax.Array, pp: jax.Array) -> jax.Array:
            def _mass_lt_p(t: jax.Array) -> jax.Array:
                w = jnp.where(pr1d.astype(jnp.float32) >= t[0], pr1d, jnp.bfloat16(0))
                m = jax.lax.reduce(w, jnp.bfloat16(0), jax.lax.add, (0,))
                return m.astype(jnp.float32)[None] < pp

            return topp_vmem.search((1,), _mass_lt_p)

        ref_thr = jax.jit(_xla_1d_search)(probs_j, p_j)
        got_thr = jax.jit(topp_vmem.vmem_threshold)(probs_j[None, :], p_j)
        np.testing.assert_array_equal(
            np.asarray(got_thr).view(np.int32), np.asarray(ref_thr).view(np.int32)
        )
        assert top_k_top_p.arm_topp_vmem_kernel() is True
    else:
        torch._dynamo.reset()
        compiled_ref = torch.compile(
            top_k_top_p.topp_mask, backend="tpu", fullgraph=True
        )
        ref_mask = compiled_ref(logits, top_p).cpu()
        assert top_k_top_p.arm_topp_vmem_kernel() is True
        torch._dynamo.reset()
        compiled_got = torch.compile(
            top_k_top_p.topp_mask, backend="tpu", fullgraph=True
        )
        got_mask = compiled_got(logits, top_p).cpu()
        assert torch.equal(got_mask.view(torch.int16), ref_mask.view(torch.int16))

    if rows <= bonus_vmem.MAX_ROWS:
        monkeypatch.setenv("TPU_SAMPLER_BONUS_VMEM_KERNEL", "1")
        monkeypatch.setattr(rs, "_bonus_vmem_op", None)
        temps = torch.full((rows, 1), 0.7, dtype=torch.bfloat16, device=device)
        top_k = torch.zeros((rows, 1), dtype=torch.int32, device=device)
        keys = torch.arange(rows, dtype=torch.int32, device=device)
        torch._dynamo.reset()
        compiled_bonus_ref = torch.compile(
            lambda lg, t, ky, tk, tp: rs.sample_bonus(
                lg, t, rs.keyed_uniform(ky, vocab), tk, tp, 0, True, False
            ),
            backend="tpu",
            fullgraph=True,
        )
        ref_tok = compiled_bonus_ref(logits, temps, keys, top_k, top_p).cpu()
        assert rs.arm_bonus_vmem_kernel(vocab) is True
        torch._dynamo.reset()
        compiled_bonus_got = torch.compile(
            rs.sample_bonus_vmem, backend="tpu", fullgraph=True
        )
        got_tok = compiled_bonus_got(logits, temps, keys, top_p).cpu()
        assert torch.equal(got_tok, ref_tok)
