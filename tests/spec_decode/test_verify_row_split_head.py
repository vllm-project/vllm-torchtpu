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
"""TPU_SPEC_VERIFY_ROW_SPLIT_HEAD on 8 simulated TP ranks: the all-to-all of
the LM head's vocab shards hands each rank exactly its blocks of the gathered
target and bonus rows, and the keyed verify on those blocks
(`random_rejection_sample_keyed_rows`) gives the unsplit keyed tokens bit for
bit."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.spec_decode.test_keyed_row_split import TP, _batch
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner


def _verify_indices(counts, padded_rows, padded_reqs):
    """`get_spec_decode_metadata`'s padded logits, target and bonus rows."""
    final, target, bonus, start = [], [], [], 0
    for n in counts:
        final += range(start, start + n + 1)
        target += range(len(final) - n - 1, len(final) - 1)
        bonus.append(len(final) - 1)
        start += n + 1 + 2  # a gap: logits rows are a subset of the hidden rows
    final += [0] * (padded_rows - len(final))
    target += [0] * (padded_rows - len(target))
    bonus += [0] * (padded_reqs - len(bonus))
    return [torch.tensor(x, dtype=torch.int32) for x in (final, target, bonus)]


@pytest.mark.parametrize("head", ["unfused", "merged", "per_set"])
@pytest.mark.parametrize("vocab", [TP * 48, TP * 48 - 5])
def test_rows_reach_their_rank(vocab, head):
    """`compute_verify_logit_rows` on 8 simulated ranks gives each rank its
    blocks of the gathered bonus and target rows of the full logits, whether
    the head is unfused, fused for both row sets at once, or fused once per
    set (each all-to-all emulated in two passes)."""
    counts = [7, 7, 3, 7, 0, 7, 7, 1, 7]
    final, target_idx, bonus_idx = _verify_indices(counts, 64, 16)
    width = -(-vocab // TP)
    hidden = torch.randn(96, 32)
    weight = torch.randn(TP * width, 32)
    full = (hidden @ weight.T)[:, :vocab]
    sends: dict[tuple[int, int], torch.Tensor] = {}
    current = {}

    def record(x):
        sends[(current["rank"], current["call"])] = x.clone()
        current["call"] += 1
        return x

    def exchange(x):
        call = current["call"]
        current["call"] += 1
        return torch.stack([sends[(s, call)][current["rank"]] for s in range(TP)])

    def fits(rows, x, tile_rows):
        assert tile_rows == final.shape[0]  # the gathered call's tile
        return head == "merged" or (head == "per_set" and rows == tile_rows)

    compute = getattr(
        tpu_runner.TPUModelRunner.compute_verify_logit_rows,
        "__wrapped__",
        tpu_runner.TPUModelRunner.compute_verify_logit_rows,
    )
    for a2a in (record, exchange):
        for r in range(TP):
            current.update(rank=r, call=0)

            def shard(x, r=r):
                return x @ weight[r * width : (r + 1) * width].T

            model = SimpleNamespace(
                compute_logits_shard=shard,
                logits_processor=SimpleNamespace(org_vocab_size=vocab),
            )
            runner = SimpleNamespace(
                model=model,
                _fused_logit_rows_fit=fits,
                _fused_logit_rows_all_to_all=lambda x, pad, tile, s=shard, a=a2a: a(
                    s(x).view(TP, -1, width)
                ),
            )
            with (
                mock.patch.object(tpu_runner, "_tp_all_to_all", a2a),
                mock.patch(
                    "vllm.distributed.get_tp_group",
                    return_value=SimpleNamespace(world_size=TP),
                ),
            ):
                bonus, target = compute(runner, hidden, final, target_idx, bonus_idx)
            if a2a is exchange:
                rows = full[final]
                assert torch.equal(target, rows[target_idx].view(TP, -1, vocab)[r])
                assert torch.equal(bonus, rows[bonus_idx].view(TP, -1, vocab)[r])


def _rows_run(batch, fault=None, apply_top_k=True, topp_kernel=False):
    """Every rank's (tokens, counter) on its blocks, each all-gather emulated
    in two passes (record each rank's blocks in call order, then hand every
    rank their rank-ordered concatenation)."""
    target, bonus = batch["target_logits"], batch["bonus_logits"]
    args = {
        k: v for k, v in batch.items() if k not in ("target_logits", "bonus_logits")
    }
    blocks: dict[tuple[int, int], torch.Tensor] = {}
    current = {}

    def record(x, dim=0):
        blocks[(current["rank"], current["call"])] = x.clone()
        current["call"] += 1
        return torch.cat([x] * TP, dim=dim)

    def gather(x, dim=0):
        call = current["call"]
        current["call"] += 1
        return torch.cat([blocks[(r, call)] for r in range(TP)], dim=dim)

    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(TP):
                current.update(rank=r, call=0)
                bonus_block = (r + 1) % TP if fault == "bonus" else r
                outs.append(
                    rs._random_rejection_sample_keyed_rows_impl(
                        target_rows=target.view(TP, -1, target.shape[-1])[r],
                        bonus_rows=bonus.view(TP, -1, bonus.shape[-1])[bonus_block],
                        topk_candidates=0,
                        apply_topk_topp=True,
                        apply_top_k=apply_top_k,
                        row_split_rank=torch.tensor([r], dtype=torch.int32),
                        row_split_tp=TP,
                        topp_kernel=topp_kernel,
                        **args,
                    )
                )
    return outs


@pytest.mark.parametrize("onehot", [False, True], ids=["gather", "onehot"])
@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_keyed_rows_match_unsplit(monkeypatch, synthetic, seed, onehot):
    """Also with TPU_SAMPLER_ONEHOT_ROW_PARAMS, against the unsplit keyed
    verify's indexed gathers."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    expected, counter = rs._random_rejection_sample_keyed_impl(**batch)
    monkeypatch.setenv("TPU_SAMPLER_ONEHOT_ROW_PARAMS", str(int(onehot)))
    for out, out_counter in _rows_run(batch):
        assert torch.equal(out, expected)
        assert torch.equal(out_counter, counter)


def test_wrong_bonus_block_is_caught(monkeypatch):
    """A rank sampling another rank's bonus rows changes the tokens on some
    seed (a request whose drafts are all accepted takes its bonus token)."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    caught = False
    for seed in range(4):
        batch = _batch(seed, True)
        expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
        caught |= any(
            not torch.equal(o, expected) for o, _ in _rows_run(batch, fault="bonus")
        )
    assert caught


@pytest.mark.parametrize(
    "synthetic,full_verify,rows,applies",
    [
        (True, True, 32, True),
        (False, False, 32, True),
        (True, False, 32, False),  # the synthetic one-row recovery: no split
        (True, True, 16, False),  # below TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS
        (True, True, 36, False),  # rows that do not divide over the ranks
    ],
)
def test_split_head_gate_is_the_samplers(
    monkeypatch, synthetic, full_verify, rows, applies
):
    """The split head takes a verify exactly when the rejection sampler would
    split its rows (`RejectionSampler.row_split_applies`)."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", str(int(full_verify)))
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    sampler = rs.RejectionSampler()
    sampler.synthetic_mode = synthetic
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), TP)
    runner = SimpleNamespace(_verify_head_split=True, rejection_sampler=sampler)
    fits = tpu_runner.TPUModelRunner._verify_head_split_fits
    assert sampler.row_split_applies(rows) == applies
    assert fits(runner, rows, 64) == applies
    assert not fits(runner, 32, 12)  # bonus rows that do not divide


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("seed", [0, 1])
def test_topp_kernel_matches_xla_words(monkeypatch, synthetic, seed):
    """TPU_SPEC_VERIFY_ROW_SPLIT_HEAD_TOPP_KERNEL through the torch bridge
    (`top_p_sample.verify_rows`: 8-row chunks, a ragged last one) and the
    split sampler, with the kernel in interpret mode: the same tokens as the
    XLA words on these rows (the sums run in another order, so a top-p
    boundary could differ in general). No request sets top-k."""
    jnp = pytest.importorskip("jax.numpy")
    import numpy as np

    from vllm_torchtpu.kernels import top_p_sample as kernel
    from vllm_torchtpu.layers.adapter.sample import top_p_sample

    def op(logits, keys, params, draft):
        out = kernel.top_p_rows(
            jnp.asarray(logits.float().numpy()).astype(jnp.bfloat16),
            jnp.asarray(keys.numpy()),
            jnp.asarray(params.numpy()),
            jnp.asarray(draft.numpy()),
            interpret=True,
            verify=True,
        )
        return torch.from_numpy(np.asarray(out).copy())

    monkeypatch.setattr(top_p_sample, "_get_verify_op", lambda: op)
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    batch["req_top_k"] = torch.zeros_like(batch["req_top_k"])
    # 12 rows per rank: one full 8-row call and a ragged 4-row one.
    for k in ("target_logits", "draft_token_ids", "segment_ids", "group_indices"):
        batch[k] = torch.cat([batch[k], batch[k][:64]])[:96]
    # Padding slots: past every request's drafts, so no slot is valid.
    batch["segment_ids"][32:] = 6  # 2 drafts
    batch["group_indices"][32:] = 5
    batch["draft_token_ids"][32:] = 0
    xla = _rows_run(batch, apply_top_k=False)
    kern = _rows_run(batch, apply_top_k=False, topp_kernel=True)
    for (a, _), (b, _) in zip(xla, kern):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "no_top_k,all_greedy,structured,logprobs,applies",
    [
        (True, False, False, None, True),
        (False, False, False, None, False),  # a request sets top-k
        (True, True, False, None, False),  # the greedy verify
        (True, False, True, None, False),  # grammar masks
        (True, False, False, 5, False),  # logprobs need every row
    ],
)
def test_split_head_steps(no_top_k, all_greedy, structured, logprobs, applies):
    """The steps `_verify_head_split_this_step` hands the split head: the
    precompile warms its sampler for no-top-k steps only."""
    runner = SimpleNamespace(
        _verify_head_split=True,
        input_batch=SimpleNamespace(
            no_top_k=no_top_k,
            all_greedy=all_greedy,
            max_num_logprobs=logprobs,
            req_id_to_index={},
        ),
        _min_tokens=SimpleNamespace(any_in=lambda reqs: False),
    )
    out = SimpleNamespace(has_structured_output_requests=structured)
    step = tpu_runner.TPUModelRunner._verify_head_split_this_step
    assert step(runner, out) == applies
