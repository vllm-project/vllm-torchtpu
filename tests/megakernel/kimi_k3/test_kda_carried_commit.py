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
"""The carried recurrent KDA commit of the attention DP2 verifies
(``KernelConfig.kda_carried_commit_shapes``): over consecutive verifies, with
requests moving rows, finishing, arriving and flushes in between, every
sequence starts from the bytes the per-verify commit would have given it, and a
flush leaves the bank the per-verify commits leave, for the recurrent bank
alone and with the convolution bank carried too (``kda_carried_conv_shapes``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.kimi_k3.decode_ops import dp_group_rows
from vllm_torchtpu.megakernel.kimi_k3.kernels import paged

pytestmark = pytest.mark.cpu_test

DP, REQUESTS, ROWS_PER, GROUP_SLOTS = 2, 8, 4, 9  # slot 0 of each group: null
ROWS = REQUESTS * ROWS_PER
SHARE, GROUP_ROWS = REQUESTS // DP, ROWS // DP
STATE = (2, 3)  # a recurrent state row's trailing shape, small


def _commit(bank, new, slots, sources, null_period):
    """paged.commit_selected_recurrent_rows as XLA: rows in order, null slots
    skipped."""
    for i in range(slots.shape[0]):
        bank = jnp.where(
            slots[i] % null_period != 0, bank.at[slots[i]].set(new[sources[i]]), bank
        )
    return bank


def _group0(fn):
    """``fn`` inside a one-device ``tp`` shard_map: this rank is in DP group 0."""
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    spec = jax.sharding.PartitionSpec()
    return jax.jit(
        jax.shard_map(fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )


def _stack_rows(slots):
    """The rows' slots as the verify op hands them to decode_paged (group rows
    placed, paged.decode_paged's operand order)."""
    order = np.argsort(dp_group_rows(ROWS, DP))
    return jnp.asarray(np.repeat(slots, ROWS_PER)[order], jnp.int32)


def _commit_rows(slots, accepted):
    """DecodeOps._finish_verify's ``[targets | sources]`` of group 0 (its
    requests 0 .. SHARE - 1; a padding request commits its last row)."""
    own, taken = slots[:SHARE], accepted[:SHARE]
    rows = np.arange(SHARE) * ROWS_PER + np.where(own == 0, ROWS_PER - 1, taken)
    local = np.where(own == 0, 0, own)
    sources = np.concatenate([rows + k * GROUP_ROWS for k in range(DP)])
    targets = np.concatenate([local + k * GROUP_SLOTS for k in range(DP)])
    return jnp.asarray(np.concatenate([targets, sources]), jnp.int32)


def _post_states(inputs, step):
    """A stand-in for the stack: each sequence's rows from its first row's input
    state (``inputs`` and the result: banks on axis 0)."""
    starts = jnp.repeat(inputs[:, ::ROWS_PER], ROWS_PER, axis=1)
    row = jnp.arange(ROWS, dtype=jnp.float32)[:, None, None]
    bank = jnp.arange(inputs.shape[0], dtype=jnp.float32)[:, None, None, None]
    return starts * 1.5 + row + 100.0 * step - 1000.0 * bank


def _commit_pipelined(conv_bank, bank, conv_new, new, slots, sources, null_period):
    """paged._commit_selected_rows_pipelined of both banks as XLA."""
    return (
        _commit(conv_bank, conv_new, slots, sources, null_period),
        _commit(bank, new, slots, sources, null_period),
    )


@pytest.mark.parametrize("conv", [False, True], ids=["recurrent", "with_conv"])
def test_carried_commit_matches_per_verify_commits(monkeypatch, conv):
    """``bank`` and ``post`` stack the carried banks on axis 0 (the recurrent
    bank, then with ``conv`` the convolution bank)."""
    monkeypatch.setattr(paged, "commit_selected_recurrent_rows", _commit)
    monkeypatch.setattr(paged, "_commit_selected_rows_pipelined", _commit_pipelined)
    null_period = GROUP_SLOTS
    entries = DP * GROUP_SLOTS

    def state_index(slots):
        return paged._group_state_index(slots, entries, DP, 4)[1]

    def inputs(bank, slots):  # what the stack reads from the slots
        return bank[:, state_index(slots)]

    def carry(bank, post, rows, slots):
        options = dict(attention_dp=DP, sequence_rows=ROWS_PER)
        if conv:
            conv_bank, recurrent, sources = paged.carry_kda_states(
                bank[0], post[0], rows, slots, conv=(bank[1], post[1]), **options
            )
            bank = jnp.stack([recurrent, conv_bank])
        else:
            recurrent, sources = paged.carry_kda_states(
                bank[0], post[0], rows, slots, **options
            )
            bank = recurrent[None]
        from_slots = bank[:, state_index(slots)]
        from_post = post[:, jnp.maximum(sources, 0)]
        live = (sources >= 0)[None, :, None, None]
        return bank, sources, jnp.where(live, from_post, from_slots)

    def flush(bank, post, rows):
        targets, sources = rows[: rows.shape[0] // 2], rows[rows.shape[0] // 2 :]
        return jax.vmap(_commit, in_axes=(0, 0, None, None, None))(
            bank, post, targets, sources, null_period
        )

    inputs, carry, flush = _group0(inputs), _group0(carry), _group0(flush)
    rng = np.random.default_rng(3)
    banks = 1 + conv
    bank = jnp.asarray(rng.standard_normal((banks, entries, *STATE)), jnp.float32)
    reference_bank, carried_bank = bank, bank
    post = jnp.zeros((banks, ROWS, *STATE), jnp.float32)
    null_rows = jnp.zeros((2 * REQUESTS,), jnp.int32)
    rows = null_rows
    # Group 0's requests' slots (1 .. GROUP_SLOTS - 1, 0 padding); group 1's
    # rows are padding here.
    slots = np.array([1, 2, 3, 0, 0, 0, 0, 0], np.int32)
    resumed_steps = 0
    for step in range(12):
        if step == 3:  # request 1 finishes; the others move up a row
            slots[:SHARE] = [1, 3, 0, 0]
        if step == 5:  # a request arrives: its import flushes first
            carried_bank, rows = flush(carried_bank, post, rows), null_rows
            slots[:SHARE] = [1, 3, 5, 0]
        if step == 8:  # two requests swap rows
            slots[:SHARE] = [3, 1, 5, 0]
        if step == 10:  # another op ran (a plain step): flushed
            carried_bank, rows = flush(carried_bank, post, rows), null_rows
        stack_slots = _stack_rows(slots)
        expected = inputs(reference_bank, stack_slots)
        carried_bank, sources, got = carry(carried_bank, post, rows, stack_slots)
        starts = np.arange(0, ROWS, ROWS_PER)
        live = np.asarray(sources)[starts] >= 0
        resumed_steps += bool(live.any())
        # A sequence reads only rows it then overwrites itself.
        first_rows = np.asarray(sources)[starts][live]
        assert (first_rows // ROWS_PER == starts[live] // ROWS_PER).all()
        np.testing.assert_array_equal(
            np.asarray(got)[:, starts], np.asarray(expected)[:, starts]
        )
        post = _post_states(got, step)
        accepted = rng.integers(0, ROWS_PER, REQUESTS)
        rows = _commit_rows(slots, accepted)
        reference_bank = flush(reference_bank, _post_states(expected, step), rows)
    np.testing.assert_array_equal(
        np.asarray(flush(carried_bank, post, rows)), np.asarray(reference_bank)
    )
    assert resumed_steps >= 8  # most verifies read carried states
