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
"""Sampler cuts on CPU, each with a fault control:

- TPU_SAMPLER_TOP_P_SKIP_PAD: the top-p kernel skips rows marked as padding;
  every other row's token is bit-identical.
- TPU_SAMPLER_KEYED_RNG: keyed uniforms equal the kernel's; a TP row split
  draws exactly its rows of the gathered draw (same tokens); the real
  verify's keyed program equals the eager path fed the same uniforms; the
  keyed tokens follow the target distribution.
- TPU_SAMPLER_SHARD_LAYOUT: the shard-layout kernel on gathered shards gives
  the dense kernel's tokens; the shard-layout counter draw is the dense one.
"""

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from vllm_torchtpu.kernels import top_p_sample as kernel  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs  # noqa: E402

VOCAB = 5 * 128
TEMPS = [0.0, 0.7, 1.0, 1.3, 0.5, 2.0, 0.9, 1.1]
TOP_P = [1.0, 0.9, 0.95, 0.5, 1.0, 0.8, 0.99, 0.7]


def _rows(rows, seed=0, vocab=VOCAB):
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(rows, vocab, generator=g) * 3).bfloat16()
    drafts = torch.randint(-1, vocab, (rows,), generator=g)
    temps = torch.tensor(TEMPS[:rows] * (rows // 8 + 1))[:rows]
    top_p = torch.tensor(TOP_P[:rows] * (rows // 8 + 1))[:rows]
    keys = torch.randint(-(2**31), 2**31 - 1, (rows,), generator=g, dtype=torch.int32)
    return logits, drafts, temps, top_p, keys


def _slab(logits, drafts, temps, top_p, u, skip_pad=False):
    rows, vocab = logits.shape
    shape = (rows, vocab // 128, 128)
    params = np.stack([temps.numpy(), top_p.numpy()]).astype(np.float32)
    u = u.numpy() if u.dim() == 1 else u.numpy().reshape(shape)
    out = kernel.top_p_rows(
        jnp.asarray(logits.float().numpy().reshape(shape)).astype(jnp.bfloat16),
        jnp.asarray(u),
        jnp.asarray(params),
        jnp.asarray(drafts.numpy().astype(np.int32)),
        interpret=True,
        skip_pad=skip_pad,
    )
    return torch.from_numpy(np.asarray(out)[:rows, 0].copy())


# --- TPU_SAMPLER_TOP_P_SKIP_PAD ---------------------------------------------


@pytest.mark.parametrize("rows,real", [(8, 1), (8, 3), (5, 5), (8, 6)])
def test_skip_pad_keeps_real_rows_bitwise(rows, real):
    logits, drafts, temps, top_p, keys = _rows(rows, seed=rows + real)
    want = _slab(logits, drafts, temps, top_p, keys)
    marked = top_p.clone()
    marked[real:] = kernel.PAD_TOP_P
    got = _slab(logits, drafts, temps, marked, keys, skip_pad=True)
    assert torch.equal(got[:real], want[:real])
    assert torch.equal(got[real:], torch.zeros(rows - real, dtype=torch.int32))


def test_skip_pad_fault_control():
    """Marking a real row as padding is caught: its token no longer matches."""
    logits, drafts, temps, top_p, keys = _rows(8, seed=11)
    want = _slab(logits, drafts, temps, top_p, keys)
    marked = top_p.clone()
    marked[2] = kernel.PAD_TOP_P
    got = _slab(logits, drafts, temps, marked, keys, skip_pad=True)
    assert not torch.equal(got[:3], want[:3])


def test_pad_top_p_is_no_top_p_for_the_xla_sampler():
    """The runner pads with PAD_TOP_P on every sampler path: XLA top-p
    treats any top_p >= 1 as no top-p, so pad rows' results are those of
    top_p 1 (and real rows never see the value)."""
    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p

    logits = torch.randn(3, VOCAB)
    top_k = torch.zeros(3, 1, dtype=torch.int32)
    one = apply_top_k_top_p(logits, top_k, torch.ones(3, 1), 0, True)
    pad = apply_top_k_top_p(logits, top_k, torch.full((3, 1), kernel.PAD_TOP_P), 0, True)
    assert torch.equal(one, pad)


# --- TPU_SAMPLER_KEYED_RNG --------------------------------------------------


def test_keyed_uniform_equals_kernel_uniforms():
    keys = torch.tensor([0, 1, -1, 2**31 - 1, -(2**31), 12345], dtype=torch.int32)
    got = rs.keyed_uniform(keys, VOCAB)
    ids = jnp.arange(VOCAB, dtype=jnp.int32)[None, :]
    want = kernel.uniform_from_key(ids, jnp.asarray(keys.numpy())[:, None])
    assert np.array_equal(got.numpy(), np.asarray(want))
    assert float(got.min()) >= 0.0 and float(got.max()) < 1.0


def test_keyed_kernel_matches_xla_recovery():
    """The kernel's own keyed uniforms vs `_recover_tokens`' XLA path fed
    keys (materialized in-graph by `keyed_uniform`)."""
    rows = 8
    logits, drafts, temps, top_p, keys = _rows(rows, seed=3)
    want = rs._recover_tokens(
        logits.float(),
        drafts,
        temps.view(-1, 1),
        torch.zeros(rows, 1, dtype=torch.int32),
        top_p.view(-1, 1),
        keys,
        0,
        True,
        None,
        apply_top_k=False,
    ).to(torch.int32)
    got = _slab(logits, drafts, temps, top_p, keys)
    assert torch.equal(got, want.view(-1))


def test_stream_keys_split_equals_gathered():
    counter = torch.tensor(77, dtype=torch.int32)
    whole = rs.stream_keys(counter, 32, rs.STREAM_RECOVER)
    parts = [
        rs.stream_keys(counter, 4, rs.STREAM_RECOVER, torch.tensor(r * 4)) for r in range(8)
    ]
    assert torch.equal(torch.cat(parts), whole)
    # Streams and counters give different keys.
    assert not torch.equal(rs.stream_keys(counter, 32, rs.STREAM_BONUS), whole)
    assert not torch.equal(rs.stream_keys(counter + 1, 32, rs.STREAM_RECOVER), whole)


def _synthetic_inputs(num_reqs, k=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    total = num_reqs * k
    draft = torch.randint(0, VOCAB, (total,), generator=g)
    num_draft = torch.full((num_reqs,), k, dtype=torch.int32)
    segment_ids = torch.arange(num_reqs).repeat_interleave(k)
    group_indices = torch.arange(k).repeat(num_reqs).to(torch.int32)
    accepted = torch.randint(0, k + 1, (num_reqs,), generator=g)
    recover_draft = torch.where(
        accepted < k, torch.randint(0, VOCAB, (num_reqs,), generator=g), -1
    )
    logits = (torch.randn(num_reqs, VOCAB, generator=g) * 3).float()
    temps = torch.tensor((TEMPS * 8)[:num_reqs]).view(-1, 1)
    top_k = torch.zeros(num_reqs, 1, dtype=torch.int32)
    top_p = torch.tensor((TOP_P * 8)[:num_reqs]).view(-1, 1)
    return (
        logits,
        recover_draft,
        accepted,
        temps,
        top_k,
        top_p,
        draft,
        num_draft,
        segment_ids,
        group_indices,
        k,
    )


@pytest.mark.parametrize("tp", [8, 4])
def test_keyed_row_split_equals_gathered(monkeypatch, tp):
    """Each rank's keyed rows + the all-gather lay out exactly the gathered
    keyed result, bit for bit (no eager draw, no row slice)."""
    num_reqs = 32
    (logits, rd, acc, temps, top_k, top_p, draft, nd, seg, grp, k) = (
        _synthetic_inputs(num_reqs, seed=tp)
    )
    counter = torch.tensor(5, dtype=torch.int32)
    want, next_counter = rs._synthetic_sample_and_assemble_keyed_impl(
        logits, rd, acc, temps, top_k, top_p, counter, draft, nd, seg, grp, k,
        apply_top_k=False,
    )
    assert int(next_counter) == 6
    per_rank = num_reqs // tp
    blocks = []
    import vllm_torchtpu.distributed.pallas_all_reduce as par

    def fake_gather(x, dim=0):
        blocks.append(x.clone())
        return torch.zeros(num_reqs, dtype=x.dtype)

    monkeypatch.setattr(par, "tp_all_gather", fake_gather)
    fn = rs.synthetic_sample_rows_and_assemble_keyed._torchdynamo_orig_callable
    for rank in range(tp):
        fn(
            logits[rank * per_rank : (rank + 1) * per_rank],
            torch.tensor([rank], dtype=torch.int32),
            rd, acc, temps, top_k, top_p, counter, draft, nd, seg, grp, k,
            apply_top_k=False,
        )
    sampled = torch.cat(blocks).to(torch.int32)
    got = rs._assemble_synthetic(sampled, acc, draft, nd, seg, grp, k)
    assert torch.equal(got, want)
    # Fault control: a rank drawing another rank's keys is caught.
    blocks.clear()
    for rank in range(tp):
        fn(
            logits[rank * per_rank : (rank + 1) * per_rank],
            torch.tensor([(rank + 1) % tp], dtype=torch.int32),
            rd, acc, temps, top_k, top_p, counter, draft, nd, seg, grp, k,
            apply_top_k=False,
        )
    bad = rs._assemble_synthetic(torch.cat(blocks).to(torch.int32), acc, draft, nd, seg, grp, k)
    assert not torch.equal(bad, want)


def _real_verify_inputs(num_reqs=4, k=3, seed=0, vocab=VOCAB):
    g = torch.Generator().manual_seed(seed)
    total = num_reqs * k
    target_logits = torch.randn(total, vocab, generator=g) * 2
    bonus_logits = torch.randn(num_reqs, vocab, generator=g) * 2
    # Drafts near the target argmax so some are accepted.
    draft = torch.where(
        torch.rand(total, generator=g) < 0.6,
        target_logits.argmax(-1),
        torch.randint(0, vocab, (total,), generator=g),
    )
    num_draft = torch.full((num_reqs,), k, dtype=torch.int32)
    segment_ids = torch.arange(num_reqs).repeat_interleave(k)
    group_indices = torch.arange(k).repeat(num_reqs).to(torch.int32)
    temps = torch.tensor([0.0, 0.8, 1.0, 1.2][:num_reqs]).view(-1, 1)
    top_k = torch.zeros(num_reqs, 1, dtype=torch.int32)
    top_p = torch.tensor([1.0, 0.9, 0.95, 0.7][:num_reqs]).view(-1, 1)
    return (draft, target_logits, bonus_logits, num_draft, segment_ids, group_indices,
            k, temps, top_k, top_p)


@pytest.mark.parametrize("variant", [(True, True), (False, True), (True, False)])
def test_real_verify_keyed_equals_eager_path_on_same_uniforms(variant):
    """The keyed real-verify program = the eager sequence (bonus sampler,
    `_random_rejection_sample_with_segment`) fed the keyed uniforms."""
    apply_topk_topp, apply_top_k = variant
    (draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p) = _real_verify_inputs()
    counter = torch.tensor(9, dtype=torch.int32)
    got, nxt = rs._random_rejection_sample_keyed_impl(
        draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p, counter, None, False,
        0, apply_topk_topp, apply_top_k,
    )
    assert int(nxt) == 10

    def eager(c=counter):
        bonus_u = rs.keyed_uniform(
            rs.stream_keys(c, bl.shape[0], rs.STREAM_BONUS), bl.shape[1]
        )
        bonus = rs.sample_bonus(
            bl, temps, bonus_u, top_k, top_p, 0, apply_topk_topp, apply_top_k
        ).view(-1)
        rows = tl.shape[0]
        return rs._random_rejection_sample_with_segment_impl(
            draft, tl, nd, bonus, seg, grp, k, temps[seg], top_k[seg], top_p[seg],
            rs.keyed_row_uniform(rs.stream_keys(c, rows, rs.STREAM_ACCEPT)),
            rs.keyed_uniform(rs.stream_keys(c, rows, rs.STREAM_RECOVER), tl.shape[1]),
            None, False, 0, apply_topk_topp, None, apply_top_k,
        )

    assert torch.equal(got, eager())
    # Fault control: the eager path on the next counter's uniforms is caught.
    assert not torch.equal(got, eager(counter + 1))


def test_sample_bonus_is_the_runner_sampler():
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class _Self:
        def _apply_temperature(self, logits, temperatures):
            return TPUModelRunner._apply_temperature(self, logits, temperatures)

    (_, _, bl, _, _, _, _, temps, top_k, top_p) = _real_verify_inputs(seed=4)
    u = torch.rand(bl.shape)
    fn = TPUModelRunner.sample_from_logits._torchdynamo_orig_callable
    want = fn(_Self(), bl, temps, u, top_k, top_p)
    got = rs.sample_bonus(bl, temps, u, top_k, top_p)
    assert torch.equal(got, want)


def test_keyed_tokens_follow_the_target_distribution():
    """Recovered tokens over many counters vs the top-p-renormalized target
    with the draft removed: chi-square at 1e-4 (exact sampler, new stream)."""
    vocab = 128
    logits = torch.tensor([[2.0, 1.5, 1.0, 0.5] + [-1.0] * (vocab - 4)])
    draft = torch.tensor([0])
    temps = torch.tensor([[1.0]])
    top_p = torch.tensor([[0.9]])
    n = 6000
    counts = torch.zeros(vocab)
    for c in range(n):
        keys = rs.stream_keys(torch.tensor(c, dtype=torch.int32), 1, rs.STREAM_RECOVER)
        tok = rs._recover_tokens(
            logits, draft, temps, torch.zeros(1, 1, dtype=torch.int32), top_p, keys,
            0, True, None, apply_top_k=False,
        )
        counts[int(tok)] += 1
    # The sampler's own target (temperature, top-p), draft removed.
    p = rs._target_probs(
        logits, temps, torch.zeros(1, 1, dtype=torch.int32), top_p, 0, True, False
    )[0]
    q = p.clone()
    q[0] = 0.0
    q = q / q.sum()
    support = q > 0
    assert counts[~support].sum() == 0
    expected = q[support] * n
    chi2 = float(((counts[support] - expected) ** 2 / expected).sum())
    from scipy.stats import chi2 as chi2_dist

    assert chi2_dist.sf(chi2, int(support.sum()) - 1) > 1e-4, (counts[support], expected)


# --- TPU_SAMPLER_SHARD_LAYOUT ------------------------------------------------


def _shards(logits, tp, lanes, fill=-7.0):
    rows, vocab = logits.shape
    width = -(-vocab // tp)
    out = torch.full((tp, rows, lanes), fill, dtype=logits.dtype)
    for g in range(tp):
        part = logits[:, g * width : (g + 1) * width]
        out[g, :, : part.shape[1]] = part
    return out, width


def _shard_tokens(shards, drafts, temps, top_p, u, width, vocab):
    params = np.stack([temps.numpy(), top_p.numpy()]).astype(np.float32)
    out = kernel.top_p_rows_shards(
        jnp.asarray(shards.float().numpy()).astype(jnp.bfloat16),
        jnp.asarray(u.numpy()),
        jnp.asarray(params),
        jnp.asarray(drafts.numpy().astype(np.int32)),
        row_width=width,
        vocab=vocab,
        interpret=True,
    )
    rows = shards.shape[1]
    assert np.asarray(out).shape == (-(-rows // 8) * 8, 128)
    return torch.from_numpy(np.asarray(out)[:rows, 0].copy())


@pytest.mark.parametrize("rows,tp,vocab", [(1, 8, 2000), (8, 8, 2000), (12, 4, 1000), (16, 8, 2000)])
def test_shard_kernel_matches_dense_kernel(rows, tp, vocab):
    """Same tokens as the dense kernel on the relayout (the sums run in
    another order: equal tokens here, distribution-exact in general)."""
    dense_vocab = -(-vocab // 128) * 128
    logits, drafts, temps, top_p, keys = _rows(rows, seed=rows * tp, vocab=dense_vocab)
    logits = logits[:, :vocab]
    drafts = drafts.clamp(max=vocab - 1)
    padded = torch.full((rows, dense_vocab), float("-inf")).bfloat16()
    padded[:, :vocab] = logits
    want = torch.cat(
        [
            _slab(padded[lo : lo + 8], drafts[lo : lo + 8], temps[lo : lo + 8],
                  top_p[lo : lo + 8], keys[lo : lo + 8])
            for lo in range(0, rows, 8)
        ]
    )
    lanes = -(-(-(-vocab // tp)) // 128) * 128
    shards, width = _shards(logits, tp, lanes)
    got = _shard_tokens(shards, drafts, temps, top_p, keys, width, vocab)
    assert torch.equal(got, want)


def test_shard_kernel_fault_control():
    """A wrong shard width (ids off by the padding) is caught."""
    rows, tp, vocab = 8, 8, 2000
    logits, drafts, temps, top_p, keys = _rows(rows, seed=21, vocab=2048)
    logits = logits[:, :vocab]
    shards, width = _shards(logits, tp, 256)
    good = _shard_tokens(shards, drafts.clamp(max=vocab - 1), temps, top_p, keys, width, vocab)
    bad = _shard_tokens(shards, drafts.clamp(max=vocab - 1), temps, top_p, keys, width + 1, vocab)
    assert not torch.equal(good, bad)


def test_shard_kernel_unkeyed_uniforms_match_counter_draw():
    """Unkeyed shard sampling reads `counter_uniform_shards`, the dense
    in-graph draw laid out like the shards: same tokens as the dense kernel
    on `counter_uniform`."""
    rows, tp, vocab = 8, 8, 2000
    counter = torch.tensor(1234, dtype=torch.int32)
    logits, drafts, temps, top_p, _ = _rows(rows, seed=5, vocab=2048)
    padded = logits.clone()
    padded[:, vocab:] = float("-inf")
    logits = logits[:, :vocab]
    drafts = drafts.clamp(max=vocab - 1)
    lanes = 256
    shards, width = _shards(logits, tp, lanes)
    u_dense = rs.counter_uniform((rows, vocab), counter)
    u_pad = torch.zeros(rows, 2048)
    u_pad[:, :vocab] = u_dense
    want = _slab(padded, drafts, temps, top_p, u_pad)
    u_shards = rs.counter_uniform_shards(counter, tp, rows, lanes, width, vocab)
    for g in range(tp):
        n = min(width, vocab - g * width)
        assert torch.equal(u_shards[g, :, :n], u_dense[:, g * width : g * width + n])
    got = _shard_tokens(shards, drafts, temps, top_p, u_shards, width, vocab)
    assert torch.equal(got, want)


@pytest.mark.parametrize("buckets", [(96, 160, 192), (8, 24, 40)])
def test_keyed_real_verify_keeps_placeholders(buckets):
    """The keyed real-verify program's inputs across decode token buckets
    (only the verify-row dim follows the bucket)."""
    from tests.utils.placeholder_signature import assert_same_placeholders

    num_reqs, vocab = 4, 256

    def make_args(t):
        g = torch.Generator().manual_seed(t)
        return (
            torch.randint(0, vocab, (t,), generator=g),
            torch.randn(t, vocab, generator=g),
            torch.randn(num_reqs, vocab, generator=g),
            torch.full((num_reqs,), 1, dtype=torch.int32),
            torch.randint(0, num_reqs, (t,), generator=g),
            torch.zeros(t, dtype=torch.int32),
            torch.rand(num_reqs, 1, generator=g) + 0.5,
            torch.zeros(num_reqs, 1, dtype=torch.int32),
            torch.full((num_reqs, 1), 0.9),
            torch.tensor(3, dtype=torch.int32),
        )

    def fn(draft, tl, bl, nd, seg, grp, temps, top_k, top_p, counter):
        return rs._random_rejection_sample_keyed_impl(
            draft, tl, bl, nd, seg, grp, 7, temps, top_k, top_p, counter, None,
            False, 0, True, False,
        )

    assert_same_placeholders({"keyed": fn}, make_args, buckets)


# --- TPU_SAMPLER_ONEHOT_ROW_PARAMS -------------------------------------------


def _onehot_verify_inputs(num_reqs, padded_reqs, k=7, seed=0, vocab=VOCAB):
    """A keyed verify at padded_reqs request slots, num_reqs real; padding
    rows carry the runner's sentinel segment id (num_reqs)."""
    g = torch.Generator().manual_seed(seed)
    rows = -(-num_reqs * k // 8) * 8 + 8
    target_logits = torch.randn(rows, vocab, generator=g) * 2
    bonus_logits = torch.randn(padded_reqs, vocab, generator=g) * 2
    draft = torch.randint(0, vocab, (rows,), generator=g)
    num_draft = torch.zeros(padded_reqs, dtype=torch.int32)
    num_draft[:num_reqs] = k
    segment_ids = torch.full((rows,), num_reqs, dtype=torch.int64)
    segment_ids[: num_reqs * k] = torch.arange(num_reqs).repeat_interleave(k)
    group_indices = torch.zeros(rows, dtype=torch.int32)
    group_indices[: num_reqs * k] = torch.arange(k).repeat(num_reqs).to(torch.int32)
    temps = (torch.rand(padded_reqs, 1, generator=g) + 0.5).bfloat16()
    temps[0] = 0.0
    top_k = torch.zeros(padded_reqs, 1, dtype=torch.int32)
    top_p = torch.rand(padded_reqs, 1, generator=g) * 0.5 + 0.5
    rates = torch.rand(k, generator=g)
    return (
        draft,
        target_logits,
        bonus_logits,
        num_draft,
        segment_ids,
        group_indices,
        k,
        temps,
        top_k,
        top_p,
        rates,
    )


@pytest.mark.parametrize("num_reqs,padded_reqs", [(13, 16), (16, 16), (3, 8)])
@pytest.mark.parametrize("synthetic", [True, False])
def test_onehot_row_params_bitwise(monkeypatch, num_reqs, padded_reqs, synthetic):
    """The keyed verify with the one-hot row lookups equals the indexed
    gathers bit for bit, the sentinel segment id past the table included."""
    from vllm_torchtpu import envs

    (draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p, rates) = (
        _onehot_verify_inputs(num_reqs, padded_reqs, seed=num_reqs)
    )
    counter = torch.tensor(11, dtype=torch.int32)

    def run():
        return rs._random_rejection_sample_keyed_impl(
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
            rates if synthetic else None,
            synthetic,
            0,
            True,
            False,
        )[0]

    monkeypatch.setattr(envs, "TPU_SAMPLER_ONEHOT_ROW_PARAMS", True, raising=False)
    got = run()
    # The indexed gathers; with no padding request the sentinel is past the
    # table, which XLA's gather clamps (CPU indexing raises).
    monkeypatch.setattr(rs, "_rows_of", lambda t, i: t[i.clamp(0, t.shape[0] - 1)])
    assert torch.equal(got, run())


def test_onehot_row_params_fault_control(monkeypatch):
    """A lookup off by one entry is caught by the same comparison."""
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_SAMPLER_ONEHOT_ROW_PARAMS", True, raising=False)
    table = torch.rand(16, 1).bfloat16()
    idx = torch.randint(0, 16, (96,), generator=torch.Generator().manual_seed(3))
    assert torch.equal(rs._rows_of(table, idx), table[idx])
    assert not torch.equal(rs._rows_of(torch.roll(table, 1, 0), idx), table[idx])


@pytest.mark.parametrize("buckets", [(96, 160, 192), (8, 24, 40)])
def test_onehot_row_params_keeps_placeholders(monkeypatch, buckets):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    num_reqs, vocab = 4, 256

    def make_args(t):
        g = torch.Generator().manual_seed(t)
        return (
            torch.randint(0, vocab, (t,), generator=g),
            torch.randn(t, vocab, generator=g),
            torch.randn(num_reqs, vocab, generator=g),
            torch.full((num_reqs,), 1, dtype=torch.int32),
            torch.randint(0, num_reqs, (t,), generator=g),
            torch.zeros(t, dtype=torch.int32),
            torch.rand(num_reqs, 1, generator=g) + 0.5,
            torch.zeros(num_reqs, 1, dtype=torch.int32),
            torch.full((num_reqs, 1), 0.9),
            torch.tensor(3, dtype=torch.int32),
        )

    def fn(draft, tl, bl, nd, seg, grp, temps, top_k, top_p, counter):
        return rs._random_rejection_sample_keyed_impl(
            draft,
            tl,
            bl,
            nd,
            seg,
            grp,
            7,
            temps,
            top_k,
            top_p,
            counter,
            None,
            False,
            0,
            True,
            False,
        )

    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="TPU_SAMPLER_ONEHOT_ROW_PARAMS",
        monkeypatch=monkeypatch,
        num_tokens=buckets,
    )


@pytest.mark.parametrize("rows,seed", [(8, 0), (5, 1), (8, 2)])
def test_dense_kernel_verify_words_match_xla(rows, seed):
    """``verify=True`` (TPU_SPEC_VERIFY_ROW_SPLIT_HEAD_TOPP_KERNEL): each
    row's (argmax, recovered token, draft probability) against the XLA verify
    words (`_verify_rows_block`, top-p only) on the same keys. The sums run
    in another order: same ids here, probabilities equal to float32
    rounding."""
    logits, drafts, temps, top_p, keys = _rows(rows, seed=seed, vocab=2048)
    want = rs._verify_rows_block(
        logits,
        drafts,
        temps.view(-1, 1).bfloat16(),
        torch.zeros(rows, 1, dtype=torch.int32),
        top_p.view(-1, 1),
        keys,
        torch.tensor([0], dtype=torch.int32),
        1,
        0,
        True,
        False,
    )
    params = np.stack([temps.bfloat16().float().numpy(), top_p.numpy()])
    out = kernel.top_p_rows(
        jnp.asarray(logits.float().numpy().reshape(rows, 16, 128)).astype(jnp.bfloat16),
        jnp.asarray(keys.numpy()),
        jnp.asarray(params.astype(np.float32)),
        jnp.asarray(drafts.numpy().astype(np.int32)),
        interpret=True,
        verify=True,
    )
    got = torch.from_numpy(np.asarray(out)[:rows, :3].copy())
    assert torch.equal(got[:, 0], want[:, 0])  # argmax
    assert torch.equal(got[:, 1], want[:, 1])  # recovered token
    sampled = temps != 0  # a greedy row's probability is never read
    torch.testing.assert_close(
        got[sampled, 2].view(torch.float32),
        want[sampled, 2].view(torch.float32),
        rtol=1e-5,
        atol=1e-7,
    )
