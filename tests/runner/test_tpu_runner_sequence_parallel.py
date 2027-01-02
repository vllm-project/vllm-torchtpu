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
"""The runner side of row-gated sequence-parallel MoE.

The communicator and the MoE layers read `sequence_parallel.is_active()` to
decide whether a step's rows are sliced over TP. Nothing but the runner sets
it, so if `forward_model` stopped recording each step's form, every step
would silently take one form and row gating would be inert. These tests pin
that wiring and the per-rank padding mask that goes with a sliced step.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import ParallelConfig

from vllm_torchtpu import _patch_sequence_parallel_moe_admission, envs
from vllm_torchtpu.layers.adapter import sequence_parallel, token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

pytestmark = pytest.mark.cpu_test

THRESHOLD = 512


@pytest.fixture
def sp_on(monkeypatch):
    monkeypatch.setattr(sequence_parallel, "enabled", lambda: True)
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *a: THRESHOLD)


@pytest.fixture
def admission(monkeypatch):
    """vLLM's ParallelConfig under the TPU's sequence-parallel MoE admission
    with TPU_MOE_SEQUENCE_PARALLEL=1: admitted with expert parallelism and
    TP > 1 only."""
    monkeypatch.setattr(
        ParallelConfig,
        "use_sequence_parallel_moe",
        ParallelConfig.use_sequence_parallel_moe,
    )
    monkeypatch.setattr(ParallelConfig, "_tpu_no_sp_moe_patch", False, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    _patch_sequence_parallel_moe_admission()


@pytest.mark.parametrize("mrope", [False, True], ids=["1d", "mrope"])
@pytest.mark.parametrize("rows,sliced", [(8, False), (511, False), (512, True)])
def test_forward_model_records_the_form_of_each_step(
    sp_on, monkeypatch, rows, sliced, mrope
):
    """The model runs with `is_active()` equal to the step's form, whatever
    the previous step left behind. The form follows the token count, which is
    the last dimension of MRoPE's (3, num_tokens) positions."""
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", not sliced)
    seen = []

    def model(**kwargs):
        seen.append(sequence_parallel.is_active())
        return torch.zeros(rows, 4)

    runner = SimpleNamespace(model=model, _megakernel=None, _token_lookback=None)
    input_ids = torch.arange(rows)
    positions = input_ids.expand(3, rows) if mrope else input_ids
    out, aux = TPUModelRunner.forward_model(runner, input_ids, positions)
    assert seen == [sliced]
    assert out.shape == (rows, 4) and aux is None


def test_forward_model_leaves_sequence_parallel_off_when_disabled(monkeypatch):
    monkeypatch.setattr(sequence_parallel, "enabled", lambda: False)
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", True)
    runner = SimpleNamespace(
        model=lambda **kwargs: torch.zeros(4096, 4),
        _megakernel=None,
        _token_lookback=None,
    )
    positions = torch.arange(4096)
    TPUModelRunner.forward_model(runner, positions, positions)
    assert sequence_parallel.is_active() is False


def _padding_runner(max_tokens=1024):
    return SimpleNamespace(
        _token_padding_state=TokenPaddingState.create(
            max_tokens, device="cpu", track_valid_tokens=True
        ),
        pcp_manager=None,
        _last_non_pcp_local_num_tokens=None,
    )


def _mask(runner, rows):
    return runner._token_padding_state.get_local_padding_mask(rows).tolist()


def _rank_view_after_update(tp_rank, **kwargs):
    """TP rank `tp_rank` of TP4 after a 512-row step with 300 real rows: the
    runner's whole mask and count, and the 128 rows its sequence-parallel MoE
    layer reads (`_local_padding_mask`)."""
    from vllm_torchtpu.layers.adapter.token_padding import _local_padding_mask

    runner = _padding_runner()
    state = TokenPaddingState.create(
        1024,
        device="cpu",
        track_valid_tokens=True,
        sequence_parallel_rank=tp_rank,
        sequence_parallel_size=4,
    )
    runner._token_padding_state = state
    TPUModelRunner._token_padding_update(runner, 512, num_valid_tokens=300, **kwargs)
    local = _local_padding_mask(state, 128, is_sequence_parallel=True)
    return _mask(runner, 512), state.get_local_valid_tokens().item(), local.tolist()


@pytest.mark.parametrize("rows_sliced", [False, True], ids=["replicated", "sliced"])
@pytest.mark.parametrize("tp_rank,rank_valid", [(0, 128), (1, 128), (2, 44), (3, 0)])
def test_each_tp_rank_reads_its_rows_of_the_whole_step_mask(
    tp_rank, rank_valid, rows_sliced
):
    """The runner writes the whole step's mask and count whether or not the
    caller says the rows are sliced, and each TP rank's layer reads its own
    128 rows from them: ranks 0 and 1 see no padding, rank 2 its last 84 rows
    (384 - 300) and rank 3 all 128."""
    whole, count, local = _rank_view_after_update(tp_rank, rows_sliced=rows_sliced)
    assert whole == [i >= 300 for i in range(512)]
    assert count == 300
    assert local == [i >= rank_valid for i in range(128)]


@pytest.mark.parametrize(
    "tp,rows,valids,kept",
    [
        (4, 512, [300], list(range(300))),
        (2, 128, [100, 20], list(range(100)) + list(range(128, 148))),
    ],
    ids=["tp4", "dp2xtp2"],
)
def test_a_gathered_tensor_of_a_sliced_step_gets_every_ranks_mask(
    monkeypatch, tp, rows, valids, kept
):
    """A sequence-parallel layer that zeroes routing weights after its EP
    gather holds DP engine blocks in rank order, each one that engine's TP
    shards in step order. The runner writes each engine's whole step mask on
    every TP rank, even for a step its caller says is sliced, so the DP
    gather of those masks lines up with the gathered rows and every rank
    keeps exactly the real rows: TP4 with 300 of 512, and DP2 x TP2 with 100
    and 20 of each engine's 128."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pcp

    states = {}
    for engine, valid in enumerate(valids):
        for tp_rank in range(tp):
            runner = _padding_runner()
            runner._token_padding_state = TokenPaddingState.create(
                1024,
                device="cpu",
                track_valid_tokens=True,
                sequence_parallel_rank=tp_rank,
                sequence_parallel_size=tp,
            )
            TPUModelRunner._token_padding_update(
                runner, rows, num_valid_tokens=valid, rows_sliced=True
            )
            states[engine, tp_rank] = runner._token_padding_state
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", True)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: None)
    num_tokens = rows * len(valids)
    for (engine, tp_rank), state in states.items():

        def all_gather(x, dim, state=state, tp_rank=tp_rank):
            own = state.get_local_padding_mask(rows).to(torch.int8)
            assert torch.equal(x, own)
            return torch.cat(
                [
                    states[e, tp_rank].get_local_padding_mask(rows).to(torch.int8)
                    for e in range(len(valids))
                ],
                dim=dim,
            )

        dp_group = SimpleNamespace(world_size=len(valids), all_gather=all_gather)
        monkeypatch.setattr(parallel_state, "get_dp_group", lambda g=dp_group: g)
        with token_padding.use_padding_state(state):
            _, weights = token_padding.zero_routing_weights_for_padding(
                torch.zeros(num_tokens, 2, dtype=torch.int32),
                torch.ones(num_tokens, 2),
                is_local_tensor=False,
                is_sequence_parallel=True,
            )
        assert [i for i in range(num_tokens) if bool(weights[i].all())] == kept, (
            engine,
            tp_rank,
        )


@pytest.mark.parametrize("rows,valid", [(512, 300), (16, 5)])
def test_every_rank_gets_the_full_mask(rows, valid):
    """A step's explicit valid count gives the whole step's mask and count:
    rows [valid, rows) are padding, so a path that reads every row does not
    see other ranks' real rows as padding."""
    runner = _padding_runner()
    TPUModelRunner._token_padding_update(runner, rows, num_valid_tokens=valid)
    assert _mask(runner, rows) == [i >= valid for i in range(rows)]
    assert runner._token_padding_state.get_local_valid_tokens().item() == valid


def _rank_state(tp_rank):
    """TP rank `tp_rank` of TP4's padding state, as the runner creates it
    under sequence-parallel MoE."""
    return TokenPaddingState.create(
        1024,
        device="cpu",
        track_valid_tokens=True,
        sequence_parallel_rank=tp_rank,
        sequence_parallel_size=4,
    )


@pytest.mark.parametrize("tp_rank", range(4))
@pytest.mark.parametrize("enable_expert_parallel", [False, True])
def test_the_moe_drops_exactly_the_padding_rows(
    sp_on, admission, monkeypatch, enable_expert_parallel, tp_rank
):
    """512 rows over TP4, the first 300 real, once the model follows each
    step's form (the Qwen3.5 model patch): the step is at the threshold, so
    it runs sliced. vLLM's decoder layers slice the rows only where
    sequence-parallel MoE is admitted: with expert parallelism each rank's MoE
    reads its own 128 rows, without it every rank's MoE reads all 512. Either
    way the MoE keeps the routing weights and the count of exactly the real
    rows."""
    monkeypatch.setattr(sequence_parallel, "_FOLLOWS_STEP_FORM", True)
    parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=enable_expert_parallel,
        distributed_executor_backend="mp",
    )
    admitted = parallel_config.use_sequence_parallel_moe
    assert admitted is enable_expert_parallel
    runner = _padding_runner()
    runner._token_padding_state = _rank_state(tp_rank)
    TPUModelRunner._token_padding_update(runner, 512, num_valid_tokens=300)
    monkeypatch.setattr(
        sequence_parallel, "_ACTIVE", sequence_parallel.step_is_sequence_parallel(512)
    )
    first, rows = (128 * tp_rank, 128) if admitted else (0, 512)
    with token_padding.use_padding_state(runner._token_padding_state):
        _, weights = token_padding.zero_routing_weights_for_padding(
            torch.zeros(rows, 2, dtype=torch.int32),
            torch.ones(rows, 2),
            is_local_tensor=True,
            is_sequence_parallel=admitted,
        )
        count = token_padding.valid_tokens_for(rows, is_sequence_parallel=admitted)
    kept = [first + i for i in range(rows) if bool(weights[i].all())]
    assert kept == [row for row in range(first, first + rows) if row < 300]
    assert count is not None and count.item() == len(kept)


@pytest.mark.parametrize("tp_rank", range(4))
@pytest.mark.parametrize(
    "rows,valid", [(16, 5), (512, 300)], ids=["small", "recorded-replicated"]
)
def test_a_replicated_step_reads_the_whole_mask_on_every_rank(
    sp_on, monkeypatch, tp_rank, rows, valid
):
    """A replicated step holds every row on every rank: a step below the
    threshold of a model that follows each step's form (16 rows), or one
    whose caller records it replicated with set_active (512 rows), as an MTP
    draft may. A sequence-parallel MoE layer then reads the whole step's mask:
    it drops exactly the padding rows, and no other rank's real rows read as
    padding."""
    monkeypatch.setattr(sequence_parallel, "_FOLLOWS_STEP_FORM", True)
    state = _rank_state(tp_rank)
    runner = _padding_runner()
    runner._token_padding_state = state
    TPUModelRunner._token_padding_update(runner, rows, num_valid_tokens=valid)
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", False)
    assert sequence_parallel.rows_are_replicated(True)
    local = token_padding._local_padding_mask(state, rows, is_sequence_parallel=True)
    assert local.tolist() == [i >= valid for i in range(rows)]
    assert _mask(runner, rows) == [i >= valid for i in range(rows)]


def test_a_replicated_step_inside_padding_of_rows_still_refuses_sequence_parallel_moe(
    monkeypatch,
):
    """padding_of_rows refuses a sequence-parallel MoE layer whatever the
    step's form: a row selection has no TP shard, and the layer's rows are no
    selection of the step's rows either when they are replicated."""
    state = _rank_state(1)
    state.update(5, 8)
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", False)
    rows = torch.tensor([3, 0, 2, 1])
    with (
        token_padding.use_padding_state(state),
        token_padding.padding_of_rows(lambda mask: mask[rows]),
    ):
        with pytest.raises(NotImplementedError, match="Sequence-parallel"):
            token_padding.mask_router_logits_for_padding(
                torch.ones(4, 3), is_sequence_parallel=True
            )
        with pytest.raises(NotImplementedError, match="Sequence-parallel"):
            token_padding.zero_routing_weights_for_padding(
                torch.zeros(4, 2, dtype=torch.int32),
                torch.ones(4, 2),
                is_local_tensor=True,
                is_sequence_parallel=True,
            )
