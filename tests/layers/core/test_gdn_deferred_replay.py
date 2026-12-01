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
"""Unit tests for N14a opt-in GDN speculative deferred-replay plumbing."""

from __future__ import annotations

import itertools
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core import gdn_deferred_replay as gdr


def test_env_flag_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TPU_GDN_SPEC_DEFERRED_REPLAY", raising=False)
    assert envs.TPU_GDN_SPEC_DEFERRED_REPLAY == "off"
    assert not gdr.deferred_replay_enabled()

    for val in ("off", "wy", "rec"):
        monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", val)
        assert gdr.deferred_replay_mode() == val
        assert gdr.deferred_replay_enabled() == (val != "off")

    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "bogus")
    with pytest.raises(ValueError, match="TPU_GDN_SPEC_DEFERRED_REPLAY"):
        _ = envs.TPU_GDN_SPEC_DEFERRED_REPLAY


@pytest.mark.parametrize("col_stride", [1664, 64, 16])
@pytest.mark.parametrize("slack", [0, 3])
def test_should_materialize_row_covers_boundary_and_next_seed(
    col_stride: int, slack: int
) -> None:
    w = 4
    mat_count = 0
    for computed in range(1, col_stride * 3):
        must = gdr.should_materialize_row(computed, w, col_stride, slack, w)
        if col_stride <= computed < 2 * col_stride:
            mat_count += int(must)

        # 1. Strict superset of spec_boundary_state.plan_copies on step t.
        boundary = (max(computed - slack, 0) // col_stride + 1) * col_stride
        if boundary <= computed + w:
            assert must, f"missed step-t boundary at computed={computed}"

        # 2. Strict superset of _collect_mamba_state_seed_copies on step t+1
        #    under any true device computed in [computed - slack, computed]
        #    and any step-t acceptance count in {1, 2, 3, 4}.
        for true_comp in range(max(0, computed - slack), computed + 1):
            curr_t = (true_comp + w - 1) // col_stride
            for accepted in (1, 2, 3, 4):
                next_comp = true_comp + accepted
                next_end = next_comp + w - 1
                if next_end // col_stride != curr_t:
                    assert must, (
                        f"missed step-(t+1) seed crossing: computed={computed} "
                        f"true={true_comp} acc={accepted} stride={col_stride}"
                    )

    if col_stride == 1664:
        # Exact edge check from Step 0: 1656 defers, 1657 materializes.
        assert not gdr.should_materialize_row(1656, 4, 1664, slack, 4)
        assert gdr.should_materialize_row(1657, 4, 1664, slack, 4)
        # Guard band is strictly tiny (< 0.8% of steps).
        assert mat_count / col_stride < 0.008

    # Edge inputs always force materialization.
    assert gdr.should_materialize_row(0, 4, col_stride, slack, 4)
    assert gdr.should_materialize_row(100, 1, col_stride, slack, 4)
    assert gdr.should_materialize_row(100, 5, col_stride, slack, 4)
    assert gdr.should_materialize_row(100, 4, 0, slack, 4)


def test_fill_must_materialize_cpu_and_padding() -> None:
    out = torch.full((8,), 99, dtype=torch.int32)
    req_ids = ["r0", "r1", "r2", "r3", "r4", None]
    computed = np.array([100, 1656, 1657, 0, 500, 10], dtype=np.int32)
    sched = {"r0": 4, "r1": 4, "r2": 4, "r3": 4, "r4": 1}
    gdr.fill_must_materialize_cpu(
        out,
        req_ids,
        computed,
        sched,
        start_index=0,
        num_reqs=5,
        col_stride=1664,
        slack=3,
    )
    assert out.tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_exhaustive_3state_transition_table() -> None:
    """Every combination of (old_meta, acc, must_mat, r_size, has_init, distinct,
    in_batched)."""
    for (
        old_meta,
        acc,
        must_mat,
        r_size,
        has_init,
        distinct,
        in_batched,
    ) in itertools.product(
        (0, 1, 2),
        (0, 1, 2, 3),
        (0, 1),
        (1, 2, 3, 4),
        (False, True),
        (False, True),
        (False, True),
    ):
        ckpt = (10, 11, 12, 13) if distinct else (10, 10, 12, 13)
        seq_len = r_size + 20 if has_init else r_size
        ref = gdr.classify_sequence_step_py(
            old_meta, acc, ckpt, must_mat, r_size, seq_len, in_batched=in_batched
        )

        slot_meta = torch.zeros((32,), dtype=torch.int32)
        slot_meta[10] = old_meta
        slot_acc = torch.zeros((32,), dtype=torch.int32)
        slot_acc[10] = acc
        state_ids = torch.tensor([10, 0], dtype=torch.int32)
        ckpt_t = torch.tensor([ckpt, (0, 0, 0, 0)], dtype=torch.int32)
        mm_t = torch.tensor([must_mat, 0], dtype=torch.int32)
        qsl = torch.tensor([0, r_size, r_size], dtype=torch.int32)
        sl = torch.tensor([seq_len, 0], dtype=torch.int32)
        dist = torch.tensor([1 if in_batched else 0, 1, 1], dtype=torch.int32)

        gdr.update_slot_replay_meta_impl(
            slot_meta, slot_acc, state_ids, ckpt_t, mm_t, qsl, sl, dist
        )
        case = (old_meta, acc, must_mat, r_size, has_init, distinct, in_batched)
        assert int(slot_meta[10].item()) == ref["new_meta"], f"mismatch for {case}"
        assert int(slot_meta[0].item()) == 0, "null block 0 must stay pinned to 0"


def test_null_and_zero_ckpt_blocks_force_materialize() -> None:
    for ckpt in ((0, 1, 2, 3), (5, 0, 2, 3), (5, 1, 0, 3), (5, 1, 2, 0)):
        slot_meta = torch.full((16,), 2, dtype=torch.int32)
        slot_meta[0] = 0
        slot_acc = torch.full((16,), 3, dtype=torch.int32)
        gdr.update_slot_replay_meta_impl(
            slot_meta,
            slot_acc,
            torch.tensor([ckpt[0]], dtype=torch.int32),
            torch.tensor([ckpt], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.tensor([1, 1, 1], dtype=torch.int32),
        )
        assert int(slot_meta[ckpt[0]].item()) == 0
        assert int(slot_meta[0].item()) == 0


def test_multistep_pool_state_machine_all_corner_cases() -> None:
    """Exact 4-block pool simulation across 32+ steps covering:
    - post-prefill first spec step
    - brand-new <=4-tok prompt (has_init=False) with poisoned B0
    - 10x consecutive acc=0 rejections & 10x consecutive acc=3 accepts
    - 32x random mixed acc in {0,1,2,3}
    - spec -> 1-tok plain decode -> spec transition
    - boundary crossing materialization (all 4 checkpoints match oracle)
    - eviction / slot reuse reset (zero stale replay leak)
    - unscheduled-for-1-step live request retaining deferred state
    - odd batch sizes (1, 3, 7) with padded null-block rows
    """
    # Exact token-history state tuple represents (conv_state, ssm_state) losslessly.
    num_blocks = 128
    pool_state: list[object] = [("POISON", i) for i in range(num_blocks)]
    pool_replay: list[list[str] | None] = [None] * num_blocks
    slot_meta = torch.zeros((num_blocks,), dtype=torch.int32)
    slot_acc = torch.zeros((num_blocks,), dtype=torch.int32)

    def run_step(
        batch_rows: list[dict],
        d0: int,
        padded_len: int,
    ) -> list[list[tuple[str, ...]]]:
        n = len(batch_rows)
        assert padded_len >= n
        state_ids = torch.zeros((padded_len,), dtype=torch.int32)
        ckpt_t = torch.zeros((padded_len, 4), dtype=torch.int32)
        mm_t = torch.zeros((padded_len,), dtype=torch.int32)
        qsl = torch.zeros((padded_len + 1,), dtype=torch.int32)
        sl = torch.zeros((padded_len,), dtype=torch.int32)
        cur = 0
        for i, row in enumerate(batch_rows):
            state_ids[i] = row["ckpt"][0]
            ckpt_t[i] = torch.tensor(row["ckpt"], dtype=torch.int32)
            mm_t[i] = row["must_mat"]
            qsl[i] = cur
            cur += len(row["tokens"])
            sl[i] = row["seq_len"]
        for i in range(n, padded_len + 1):
            qsl[i] = cur
        dist = torch.tensor([d0, d0, n], dtype=torch.int32)

        # Simulate kernel execution (READ-ONLY slot_meta and slot_acc across 48L).
        step_outs: list[list[tuple[str, ...]]] = []
        for i, row in enumerate(batch_rows):
            toks = row["tokens"]
            b0, b1, b2, b3 = row["ckpt"]
            if i >= d0:
                # Stock PER_SEQ prefill writes final materialized state to B0.
                st = () if row["seq_len"] == len(toks) else pool_state[b0]
                assert isinstance(st, tuple)
                outs = []
                for tk in toks:
                    st = (*st, tk)
                    outs.append(st)
                pool_state[b0] = st
                step_outs.append(outs)
                continue

            old_m = int(slot_meta[b0].item())
            acc = int(slot_acc[b0].item())
            plan = gdr.classify_sequence_step_py(
                old_m, acc, row["ckpt"], row["must_mat"], len(toks), row["seq_len"]
            )
            # Read phase (completes strictly before any write to B0/B1/B3).
            if row["seq_len"] == len(toks):
                s_prev: tuple[str, ...] = ()
            else:
                rb = pool_state[plan["read_block"]]
                assert isinstance(rb, tuple), f"read POISON from {plan['read_block']}"
                s_prev = rb
                if plan["replay_len"] > 0:
                    rp = pool_replay[plan["replay_block"]]
                    assert rp is not None and len(rp) == 3
                    for rt in rp[: plan["replay_len"]]:
                        s_prev = (*s_prev, rt)

            # Compute phase.
            outs = []
            s_cur = s_prev
            for tk in toks:
                s_cur = (*s_cur, tk)
                outs.append(s_cur)
            step_outs.append(outs)

            # Write phase.
            if plan["bucket"] == gdr.BUCKET_ACC_1R1W:
                pool_state[plan["end_block"]] = outs[3]
                pool_replay[b1] = list(toks[:3])
            elif plan["bucket"] == gdr.BUCKET_REJ_1R2W:
                pool_state[plan["commit_block"]] = s_prev
                pool_state[plan["end_block"]] = outs[3]
                pool_replay[b1] = list(toks[:3])
            else:
                for t_idx, st_t in enumerate(outs[:4]):
                    pool_state[row["ckpt"][t_idx]] = st_t
                pool_replay[b1] = None

        # Post-forward meta update using OLD slot_acc (before sampling updates it!).
        gdr.update_slot_replay_meta_impl(
            slot_meta, slot_acc, state_ids, ckpt_t, mm_t, qsl, sl, dist
        )
        assert int(slot_meta[0].item()) == 0
        # Post-sampling slot_acc update.
        for i, row in enumerate(batch_rows):
            slot_acc[row["ckpt"][0]] = row["next_acc"]
        return step_outs

    rng = np.random.default_rng(2026)

    # Track 3 concurrent sequences:
    #   seq A: prefilled, then 10x acc=0, 10x acc=3, 32x random, boundary crossing,
    # 1-tok decode, spec
    #   seq B: brand-new 4-tok prompt (has_init=False) on poisoned B0!
    #   seq C: unscheduled on odd steps, then evicted & slot reused by seq D!
    ckpt_a = (4, 5, 6, 7)
    ckpt_b = (8, 9, 10, 11)
    ckpt_c = (12, 13, 14, 15)
    oracle_a: tuple[str, ...] = ("pA0", "pA1", "pA2", "pA3", "pA4")
    oracle_b: tuple[str, ...] = ()
    oracle_c: tuple[str, ...] = ("pC0", "pC1", "pC2", "pC3", "pC4")

    # Step 0: Mixed batch — A (prefill in PER_SEQ), C (prefill in PER_SEQ), B (brand-new
    # 4-tok in BATCHED on poisoned B0!).
    b_toks = ["b0_0", "b0_1", "b0_2", "b0_3"]
    outs0 = run_step(
        [
            {
                "ckpt": ckpt_b,
                "tokens": b_toks,
                "seq_len": 4,
                "must_mat": 0,
                "next_acc": 0,
            },
            {
                "ckpt": ckpt_a,
                "tokens": list(oracle_a),
                "seq_len": 5,
                "must_mat": 1,
                "next_acc": 0,
            },
            {
                "ckpt": ckpt_c,
                "tokens": list(oracle_c),
                "seq_len": 5,
                "must_mat": 1,
                "next_acc": 0,
            },
        ],
        d0=1,
        padded_len=7,  # odd padded batch size!
    )
    assert outs0[0][-1] == tuple(b_toks)
    assert int(slot_meta[ckpt_b[0]].item()) == 0  # has_init=False forced Bucket C
    assert int(slot_meta[ckpt_a[0]].item()) == 0
    assert int(slot_meta[ckpt_c[0]].item()) == 0
    oracle_b = ("b0_0",)

    # 52 verify steps for A (10x acc=0, 10x acc=3, 32x random), C unscheduled on odd
    # steps.
    acc_schedule = [0] * 10 + [3] * 10 + rng.integers(0, 4, size=32).tolist()
    for step, acc_a in enumerate(acc_schedule, start=1):
        # Force boundary materialization on step 25 and verify all 4 checkpoints match
        # oracle!
        mat_a = 1 if step == 25 else 0
        toks_a = [f"a{step}_{t}" for t in range(4)]
        acc_b = int(rng.integers(0, 4))
        toks_b = [f"b{step}_{t}" for t in range(4)]
        rows = [
            {
                "ckpt": ckpt_a,
                "tokens": toks_a,
                "seq_len": len(oracle_a) + 4,
                "must_mat": mat_a,
                "next_acc": acc_a,
            },
            {
                "ckpt": ckpt_b,
                "tokens": toks_b,
                "seq_len": len(oracle_b) + 4,
                "must_mat": 0,
                "next_acc": acc_b,
            },
        ]
        include_c = step % 2 == 0
        if include_c:
            acc_c = int(rng.integers(0, 4))
            toks_c = [f"c{step}_{t}" for t in range(4)]
            rows.append(
                {
                    "ckpt": ckpt_c,
                    "tokens": toks_c,
                    "seq_len": len(oracle_c) + 4,
                    "must_mat": 0,
                    "next_acc": acc_c,
                }
            )
        outs = run_step(rows, d0=len(rows), padded_len=3)
        for t in range(4):
            assert outs[0][t] == (*oracle_a, *toks_a[: t + 1])
            assert outs[1][t] == (*oracle_b, *toks_b[: t + 1])
        if mat_a:
            # Boundary crossing check: ALL 4 checkpoints B0..B3 must be materialized &
            # exact!
            assert int(slot_meta[ckpt_a[0]].item()) == 0
            for t in range(4):
                assert pool_state[ckpt_a[t]] == (*oracle_a, *toks_a[: t + 1])
        oracle_a = (*oracle_a, *toks_a[: acc_a + 1])
        oracle_b = (*oracle_b, *toks_b[: acc_b + 1])
        if include_c:
            for t in range(4):
                assert outs[2][t] == (*oracle_c, *toks_c[: t + 1])
            oracle_c = (*oracle_c, *toks_c[: acc_c + 1])

    # Spec -> 1-tok plain decode -> spec transition on A (odd batch size B=1).
    assert int(slot_meta[ckpt_a[0]].item()) in (1, 2)
    outs_plain = run_step(
        [
            {
                "ckpt": ckpt_a,
                "tokens": ["a_plain"],
                "seq_len": len(oracle_a) + 1,
                "must_mat": 0,
                "next_acc": 0,
            }
        ],
        d0=1,
        padded_len=1,
    )
    oracle_a = (*oracle_a, "a_plain")
    assert outs_plain[0][0] == oracle_a
    assert int(slot_meta[ckpt_a[0]].item()) == 0
    assert pool_state[ckpt_a[0]] == oracle_a

    # Resume spec on A right after 1-tok plain decode.
    toks_resume = ["ar0", "ar1", "ar2", "ar3"]
    outs_res = run_step(
        [
            {
                "ckpt": ckpt_a,
                "tokens": toks_resume,
                "seq_len": len(oracle_a) + 4,
                "must_mat": 0,
                "next_acc": 2,
            }
        ],
        d0=1,
        padded_len=1,
    )
    assert outs_res[0][3] == (*oracle_a, *toks_resume)

    # Evict C and immediately reuse ckpt_c for brand-new seq D (reset read_offsets +
    # replay_meta).
    assert int(slot_meta[ckpt_c[0]].item()) in (1, 2)
    slot_acc[ckpt_c[0]] = 0
    slot_meta[ckpt_c[0]] = 0
    oracle_d = ("d0", "d1", "d2", "d3", "d4")
    run_step(
        [
            {
                "ckpt": ckpt_c,
                "tokens": list(oracle_d),
                "seq_len": 5,
                "must_mat": 1,
                "next_acc": 0,
            }
        ],
        d0=0,
        padded_len=1,
    )
    toks_d = ["ds0", "ds1", "ds2", "ds3"]
    outs_d = run_step(
        [
            {
                "ckpt": ckpt_c,
                "tokens": toks_d,
                "seq_len": 9,
                "must_mat": 0,
                "next_acc": 3,
            }
        ],
        d0=1,
        padded_len=1,
    )
    assert outs_d[0][3] == (*oracle_d, *toks_d)


def test_wrapper_deferred_replay_hook_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify wrapper.py hook dispatches to spec_deferred_replay with exact
    #343/#345 contract and falls back cleanly on off / K!=3 / is_kda / bf16 / tiny
    state."""
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.kernels.gdn.v3 import config as gdn_config
    from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_wrapper

    calls: list[dict] = []
    stock_calls: list[str] = []

    stub_mod = types.ModuleType("vllm_torchtpu.kernels.gdn.v3.spec_deferred_replay")

    def fake_run(
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        ckpt_indices,
        read_offsets,
        replay_meta,
        must_materialize,
        seq_lens,
        end_seq,
        *,
        mode,
        n_kq,
        n_v,
        d_k,
        d_v,
        kernel_size=4,
        num_spec_tokens=3,
        compute_precision=jnp.float32,
        is_shared=True,
        zero_initialize_out=False,
    ):
        calls.append(
            {
                "mode": mode,
                "qkv_shape": qkv.shape,
                "conv_weight_shape": conv_weight.shape,
                "states_is_tuple": isinstance(states, tuple),
                "conv_state_shape": states[0].shape
                if isinstance(states, tuple)
                else None,
                "ckpt_shape": ckpt_indices.shape,
                "replay_meta_shape": replay_meta.shape,
                "must_mat_shape": must_materialize.shape,
                "is_shared": is_shared,
                "num_spec_tokens": num_spec_tokens,
            }
        )
        out = jnp.ones((qkv.shape[0], n_v, d_v), dtype=qkv.dtype) * 7.0
        return states, out

    stub_mod.run_spec_deferred_replay_batched = fake_run  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.kernels.gdn.v3.spec_deferred_replay", stub_mod
    )
    monkeypatch.setattr(
        gdn_wrapper.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_lanes=128, num_sublanes=8, vmem_capacity_bytes=64 * 1024 * 1024
        ),
    )

    def fake_pallas_call(*args, **kwargs):
        stock_calls.append(kwargs.get("name", "stock"))
        out_shape = kwargs["out_shape"]

        def _invoke(*xs):
            # Return zeros matching out_shape=(out_act, in_states)
            out_a = jnp.zeros(out_shape[0].shape, dtype=out_shape[0].dtype)
            return out_a, xs[4]

        return _invoke

    monkeypatch.setattr(gdn_wrapper.pl, "pallas_call", fake_pallas_call)
    # Bypass jit cache so monkeypatched stubs execute directly in Python.
    raw_fn = gdn_wrapper.fused_conv1d_gdn.__wrapped__

    n_kq, n_v, d_k, d_v, ksz = 2, 4, 128, 128, 4
    dim = 2 * n_kq * d_k + n_v * d_v  # 1024
    num_blocks, num_seqs, batch_size = 16, 2, 8

    def make_inputs(rec_dtype=jnp.float32, num_spec=3, with_dr=True, d0=2, d2=2):
        conv_s = jnp.zeros((num_blocks, ksz - 1, dim), dtype=jnp.float32)
        rec_s = jnp.zeros((num_blocks, n_v, d_k, d_v), dtype=rec_dtype)
        return dict(
            qkv=jnp.zeros((batch_size, dim), dtype=jnp.bfloat16),
            b=jnp.zeros((batch_size, n_v), dtype=jnp.bfloat16),
            a=jnp.zeros((batch_size, n_v), dtype=jnp.bfloat16),
            states=(conv_s, rec_s),
            conv_weight=jnp.zeros((dim, 1, ksz), dtype=jnp.float32),
            conv_bias=None,
            a_log=jnp.zeros((n_v,), dtype=jnp.float32),
            dt_bias=jnp.zeros((n_v,), dtype=jnp.float32),
            query_start_loc=jnp.array([0, 4, 8], dtype=jnp.int32),
            state_indices=jnp.array([4, 8], dtype=jnp.int32),
            distribution=jnp.array([d0, d0, d2], dtype=jnp.int32),
            seq_lens=jnp.array([32, 32], dtype=jnp.int32),
            read_offsets=jnp.array([3, 1], dtype=jnp.int32),
            ckpt_indices=jnp.array(
                [list(range(4, 4 + num_spec + 1)), list(range(8, 8 + num_spec + 1))],
                dtype=jnp.int32,
            ),
            replay_meta=jnp.array([1, 2], dtype=jnp.int32) if with_dr else None,
            must_materialize=jnp.array([0, 0], dtype=jnp.int32) if with_dr else None,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=ksz,
            num_spec_tokens=num_spec,
        )

    # 1. Active mode="wy" (batched_only=True): hits stub with pre-swap conv_weight &
    # unreshaped states!
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "wy")
    st_out, out = raw_fn(**make_inputs(), batched_only=True)
    assert len(calls) == 1 and len(stock_calls) == 0
    assert calls[0]["mode"] == "wy"
    assert calls[0]["conv_weight_shape"] == (dim, 1, ksz)
    assert calls[0]["conv_state_shape"] == (num_blocks, ksz - 1, dim)
    assert calls[0]["ckpt_shape"] == (num_seqs, 4)
    assert out.shape == (batch_size, n_v * d_v)
    assert float(out[0, 0]) == 7.0
    assert st_out[0].shape == (num_blocks, ksz - 1, dim)

    # 2. Mixed batch (d0=1 < d2=2): calls stub AND then traces stock PER_SEQ branch.
    calls.clear()
    stock_calls.clear()
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")
    raw_fn(**make_inputs(d0=1, d2=2))
    assert len(calls) == 1 and calls[0]["mode"] == "rec"
    assert any("per_seq" in name for name in stock_calls)

    # 3. Default "off": never invokes stub.
    calls.clear()
    stock_calls.clear()
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "off")
    raw_fn(**make_inputs(), batched_only=True)
    assert len(calls) == 0 and len(stock_calls) == 1

    # 4. Fallbacks: K!=3, is_kda, bf16 recurrent state all skip stub cleanly.
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "wy")
    for label, overrides in [
        ("k2", dict(num_spec=2)),
        ("bf16_rec", dict(rec_dtype=jnp.bfloat16)),
    ]:
        calls.clear()
        stock_calls.clear()
        raw_fn(**make_inputs(**overrides), batched_only=True)
        assert len(calls) == 0 and len(stock_calls) == 1, f"{label} did not fall back"

    calls.clear()
    stock_calls.clear()
    kda_kw = make_inputs()
    kda_kw["a"] = jnp.zeros((batch_size, n_v * d_k), dtype=jnp.bfloat16)
    kda_kw["dt_bias"] = jnp.zeros((n_v, d_k), dtype=jnp.float32)
    raw_fn(**kda_kw, attention_mode=gdn_config.AttentionMode.KDA, batched_only=True)
    assert len(calls) == 0 and len(stock_calls) == 1

    # 5. Missing replay_meta (None) falls back cleanly.
    calls.clear()
    stock_calls.clear()
    raw_fn(**make_inputs(with_dr=False), batched_only=True)
    assert len(calls) == 0 and len(stock_calls) == 1


def test_multi_group_update_ordering() -> None:
    """Two unified-pool mamba groups update distinct block IDs using OLD acc."""
    slot_meta = torch.zeros((40,), dtype=torch.int32)
    slot_acc = torch.zeros((40,), dtype=torch.int32)
    # Group 0 base slots: [4, 8]; Group 1 base slots: [20, 24].
    slot_meta[4], slot_meta[8] = 1, 2
    slot_meta[20], slot_meta[24] = 1, 2
    # OLD acc: seq 0 had full accept (3), seq 1 rejected (1).
    slot_acc[4], slot_acc[8] = 3, 1
    slot_acc[20], slot_acc[24] = 3, 1

    qsl = torch.tensor([0, 4, 8, 8], dtype=torch.int32)
    sl = torch.tensor([64, 64, 0], dtype=torch.int32)
    mm = torch.tensor([0, 0, 0], dtype=torch.int32)
    dist = torch.tensor([2, 2, 2], dtype=torch.int32)

    for base0, base1 in ((4, 8), (20, 24)):
        s_ids = torch.tensor([base0, base1, 0], dtype=torch.int32)
        ck = torch.tensor(
            [
                [base0, base0 + 1, base0 + 2, base0 + 3],
                [base1, base1 + 1, base1 + 2, base1 + 3],
                [0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        gdr.update_slot_replay_meta(slot_meta, slot_acc, s_ids, ck, mm, qsl, sl, dist)

    # seq 0 (old=1, acc=3 -> 2); seq 1 (old=2, acc=1 -> 2); null 0 -> 0.
    assert (slot_meta[4].item(), slot_meta[8].item()) == (2, 2)
    assert (slot_meta[20].item(), slot_meta[24].item()) == (2, 2)
    assert slot_meta[0].item() == 0
