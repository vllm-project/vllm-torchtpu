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
"""Hy4-Flash's DFly proposer: the selections it hands the draft, its ties to
the target's layers, and its compiled block builder."""

from types import SimpleNamespace

import pytest
import torch

from tests.models.hy_v4_flash.settings_test_utils import install_settings
from vllm_torchtpu.models.hy_v4_flash import dfly_proposer
from vllm_torchtpu.models.hy_v4_flash.dfly_config import DFlySettings
from vllm_torchtpu.models.hy_v4_flash.dfly_proposer import (
    DFlyProposer,
    with_block_groups,
)
from vllm_torchtpu.models.hy_v4_flash.kernels import token_memory_sc
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

BLOCK, GROUP, WORDS = 6, 4, 128


def _bits(*groups: int) -> list[int]:
    """`[WORDS]` int32 words with `groups` set."""
    words = [0] * WORDS
    for group in groups:
        words[group // 32] |= 1 << (group % 32)
    return [w - (1 << 32) if w >= 1 << 31 else w for w in words]


def test_appends_each_rows_slot_states_and_its_index_line(tmp_path):
    path = str(tmp_path / "dump")
    states = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4).bfloat16()
    drafts = torch.tensor([[5, 6, 7], [8, 9, 10]])
    args = (torch.tensor([40, 12]), torch.tensor([3, 4]), drafts, states)

    dfly_proposer.append_training_rows(path, ["a", "b"], *args)
    dfly_proposer.append_training_rows(path, ["c"], *(x[:1] for x in args))

    assert (tmp_path / "dump.idx").read_text().splitlines() == [
        "a 40 3 5,6,7",
        "b 12 4 8,9,10",
        "c 40 3 5,6,7",
    ]
    raw = torch.frombuffer(
        bytearray((tmp_path / "dump.bin").read_bytes()), dtype=torch.int16
    )
    got = raw.view(torch.bfloat16).view(3, 3, 4)
    assert torch.equal(got, torch.cat([states, states[:1]]))


def test_adds_the_groups_the_block_spans():
    words = torch.tensor([_bits(3), _bits(), _bits()], dtype=torch.int32)
    # Positions 1..6, 126..131 (across a word) and 8..13.
    anchor = torch.tensor([1, 126, 8])

    got = with_block_groups(words.unsqueeze(1), anchor, BLOCK, GROUP)

    want = [_bits(0, 1, 3), _bits(31, 32), _bits(2, 3)]
    assert got.shape == (3, 1, WORDS)
    assert got.squeeze(1).tolist() == want


def test_draft_layers_take_the_target_layers_cache_and_selections(monkeypatch):
    """Each draft layer's MLA reads and writes under its target KV layer's
    name and leaves no cache entry of its own; each index layer keeps its
    selections once, in draft-layer order."""

    def attn(name):
        kept = []
        return SimpleNamespace(
            mla_attn=SimpleNamespace(layer_name=name),
            keep_selections=lambda rows, width: kept.append((rows, width)),
            selection_snapshot=name,
            kept=kept,
        )

    target_layers = [SimpleNamespace(self_attn=attn(f"t{i}")) for i in range(4)]
    draft_layers = [SimpleNamespace(self_attn=attn(f"d{i}")) for i in range(2)]
    draft = SimpleNamespace(
        model=SimpleNamespace(layers=draft_layers), bind_target=lambda t: None
    )
    registered = {"d0": "draft", "d1": "draft", "t1": "target"}
    proposer = DFlyProposer.__new__(DFlyProposer)
    proposer.runner = SimpleNamespace(most_model_len=None, max_num_tokens=64)
    proposer.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=registered)
    )
    proposer.settings = DFlySettings(
        block_size=BLOCK,
        kv_layers=(1, 3),
        index_layers=(2, 2),
        mask_token_id=0,
        ffn_width=None,
        hidden_correction_width=8,
        post_proj_norm=True,
    )
    proposer._words = WORDS
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=BLOCK - 1)
    install_settings(monkeypatch)
    monkeypatch.setattr(
        DFlyProposer,
        "_load_draft_model",
        lambda self: setattr(self, "draft_model", draft),
    )

    proposer.load_model(SimpleNamespace(model=SimpleNamespace(layers=target_layers)))

    assert [layer.self_attn.mla_attn.layer_name for layer in draft_layers] == [
        "t1",
        "t3",
    ]
    assert registered == {"t1": "target"}
    assert proposer._draft_attn_layer_names == {"t1", "t3"}
    assert target_layers[2].self_attn.kept == [(64, WORDS)]
    assert proposer._snapshots == ("t2", "t2")


@pytest.mark.tpu_test
def test_builds_each_requests_block_from_its_accepted_tokens():
    """A verify window that accepted 2 drafts, a prompt chunk, a window whose
    block would end past max_model_len, and a padding row."""
    device = torch.device("tpu")
    hidden_size, rows, padded_len = 8, 4, 24
    proposer = DFlyProposer.__new__(DFlyProposer)
    proposer._max_model_len = 210
    proposer.mask_token_id = 999
    proposer._group_size = GROUP
    # Token rows: request 0 at 0..5, 1 at 6..9, 2 at 10..15.
    qsl = torch.tensor([0, 6, 10, 16, 16], dtype=torch.int32)
    positions = torch.cat(
        (torch.arange(100, 106), torch.arange(0, 4), torch.arange(200, 206))
    ).to(torch.int32)
    invalid = INVALID_TOKEN_ID
    next_tokens = torch.tensor(
        [
            [11, 12, 13, invalid, invalid, invalid],
            [21, invalid, invalid, invalid, invalid, invalid],
            [31, 32, 33, 34, 35, 36],
        ],
        dtype=torch.int32,
    )
    draft_lengths = torch.tensor([5, 0, 5, 0], dtype=torch.int32)
    target_hidden = torch.arange(16 * hidden_size, dtype=torch.float32).view(16, -1)
    gen = torch.Generator().manual_seed(0)
    snapshots = tuple(
        torch.randint(
            -(2**31), 2**31 - 1, (32, 1, WORDS), generator=gen, dtype=torch.int32
        )
        for _ in range(2)
    )

    got = proposer._tpu_build_dfly_inputs_next_tokens(
        *(t.to(device) for t in (next_tokens, draft_lengths, qsl, positions)),
        torch.tensor(3, dtype=torch.int32).to(device),
        target_hidden.to(device),
        tuple(s.to(device) for s in snapshots),
        BLOCK,
        padded_len,
    )
    input_ids, block_positions, seq_lens, active, hidden, words, bonus = (
        t.cpu() for t in got
    )

    mask = [999] * 5
    assert input_ids.tolist() == [13, *mask, 21, *mask, 36, *mask, 999, *mask]
    # The inactive window and the padding row draft at positions 0..5.
    assert block_positions.view(rows, BLOCK)[:, 0].tolist() == [103, 4, 0, 0]
    assert seq_lens.tolist() == [109, 10, 6, 6]
    assert active.tolist() == [True, True, False, False]
    # The live requests' bonus rows, on each token of their blocks.
    sources = [2, 9, 15]
    want = target_hidden[sources].repeat_interleave(BLOCK, dim=0)
    assert hidden.shape == (padded_len, hidden_size)
    assert torch.equal(hidden[: 3 * BLOCK], want)
    assert bonus.tolist() == [13, 21, 36, 999]
    block_groups = [(25, 26, 27), (1, 2), (0, 1)]
    for layer, snapshot in enumerate(snapshots):
        for row, (source, groups) in enumerate(zip(sources, block_groups)):
            want = snapshot[source, 0] | torch.tensor(_bits(*groups))
            block = words[layer, row * BLOCK : (row + 1) * BLOCK, 0]
            assert torch.equal(block, want.expand(BLOCK, -1)), (layer, row)

    tables = torch.arange(1, 4 * 3 + 1, dtype=torch.int32)
    nulled = dfly_proposer._null_rows(tables.to(device), active.to(device), rows)
    assert nulled.cpu().tolist() == [1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0]


def test_register_names_the_draft_and_builds_its_proposer(monkeypatch):
    """`register()` names the DFly draft as `dfly_config` does (it may not
    import it) and builds its proposer for that architecture."""
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu.models import hy_v4_flash
    from vllm_torchtpu.models.hy_v4_flash import dfly_config
    from vllm_torchtpu.runner import model_adapters
    from vllm_torchtpu.spec_decode import proposer_registry

    models, proposers = {}, {}
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda arch, path: models.update({arch: path})
    )
    monkeypatch.setattr(model_adapters, "register_model_adapter", lambda *a: None)
    monkeypatch.setattr(
        proposer_registry,
        "register_draft_proposer",
        lambda archs, factory: proposers.update(dict.fromkeys(archs, factory)),
    )
    built = []
    monkeypatch.setattr(
        dfly_proposer.DFlyProposer,
        "__init__",
        lambda self, runner, config: built.append((runner, config)),
    )

    hy_v4_flash.register()

    arch = dfly_config.DRAFT_ARCHITECTURE
    assert models[arch] == "vllm_torchtpu.models.hy_v4_flash.dfly:" + arch
    assert list(proposers) == [arch]
    assert isinstance(proposers[arch]("runner", "config"), DFlyProposer)
    assert built == [("runner", "config")]


@pytest.mark.parametrize("memory", [True, False])
def test_warm_up_leaves_the_routing_as_at_start(monkeypatch, memory):
    """The warm-up's synthetic steps routed through the drafter: after it,
    the route state, the calibration and, with the token memory, its rates
    and tokens are a new start's (the ranks' warm-up tokens and outcomes
    differ)."""
    from vllm_torchtpu.models.hy_v4_flash.hooks import HYV4FlashHooks

    install_settings(monkeypatch, dfly_skip_drafts=True, dfly_memory=memory)
    slots, k, cpu = 3, 5, torch.device("cpu")
    proposer = DFlyProposer.__new__(DFlyProposer)
    proposer.runner = SimpleNamespace(device=cpu, drafter=proposer)
    proposer.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=slots)
    )
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    proposer._max_model_len = 100
    proposer._history = proposer._local = None
    proposer._rates = torch.empty(0)
    proposer._skip_below = torch.tensor(0.0)
    proposer.reset_routing()
    names = ("_rates", "_calibration", "_route_state", "_history", "_local")
    start = {name: getattr(proposer, name) for name in names}
    if memory:
        assert start["_route_state"].shape == (slots + 1, 5 + 4 * k)
        # Rows of whole SparseCore scan chunks, and a scratch row.
        assert start["_history"].shape == (slots + 1, token_memory_sc.CHUNK)
        assert (start["_history"] == -1).all()
        assert len(proposer._route_tuple(torch.zeros(2, dtype=torch.int32))) == 7
    else:
        assert start["_route_state"].shape == (slots + 1, 2 * k)
        assert start["_history"] is None and start["_local"] is None
        assert start["_rates"].numel() == 0
        assert len(proposer._route_tuple(torch.zeros(2, dtype=torch.int32))) == 4
    # A warm-up's steps: slots taken, tokens written, outcomes learned.
    proposer._slots.rows({"a"}, ["a"])
    for name, value in start.items():
        if value is not None:
            setattr(proposer, name, value + 1)
    HYV4FlashHooks().after_warmup(proposer.runner)
    for name, value in start.items():
        if value is None:
            assert getattr(proposer, name) is None
        elif memory or name != "_rates":
            assert torch.equal(getattr(proposer, name), value)
    # The first request takes the first slot again.
    assert proposer._slots.rows({"b"}, ["b"]) == ([0], [0])


@pytest.mark.parametrize(
    ("memory", "num_speculative_tokens", "block"),
    [(False, 5, 6), (False, 7, 8), (True, 5, 6), (True, 7, 8), (True, 13, 8)],
)
def test_the_drafters_block_ends_at_its_own_last_draft(
    monkeypatch, memory, num_speculative_tokens, block
):
    install_settings(monkeypatch, dfly_skip_drafts=True, dfly_memory=memory)
    proposer = DFlyProposer.__new__(DFlyProposer)
    assert proposer._query_block_size(num_speculative_tokens) == block


def test_a_drafter_without_the_memory_takes_no_window_past_its_own_drafts(
    monkeypatch,
):
    install_settings(monkeypatch, dfly_skip_drafts=True)
    proposer = DFlyProposer.__new__(DFlyProposer)
    with pytest.raises(ValueError, match="set hy4_flash.dfly_memory to true"):
        proposer._query_block_size(13)


def test_hands_out_the_second_path_only_for_the_one_request_it_drafted():
    proposer = DFlyProposer.__new__(DFlyProposer)
    depth = torch.tensor([2, 0], dtype=torch.int32)
    path = torch.arange(14).view(2, 7)
    proposer._tree = (depth, path)
    proposer._tree_req_ids = ["a"]

    got = proposer.tree_path("a")

    assert got is not None and got[0].tolist() == [2]
    assert got[1].tolist() == [list(range(7))]
    assert proposer.tree_path("b") is None
    proposer._tree_req_ids = ["a", "b"]
    assert proposer.tree_path("a") is None
    proposer._tree = None
    proposer._tree_req_ids = ["a"]
    assert proposer.tree_path("a") is None


def test_only_the_draft_bucket_within_the_context_limit_drafts_a_second_path():
    proposer = DFlyProposer.__new__(DFlyProposer)
    proposer._tree_cut = torch.tensor(0.05)
    proposer._tree_bucket = 16
    proposer._tree_active = True
    assert proposer._drafts_tree(16)
    assert not proposer._drafts_tree(32)
    # Past `dfly_tree_max_context` the bucket runs its plain program.
    proposer._tree_active = False
    assert not proposer._drafts_tree(16)
    proposer._tree_cut, proposer._tree_active = None, True
    assert not proposer._drafts_tree(16)


def test_routing_uploads_reach_the_device_without_blocking(monkeypatch, h2d_copies):
    """Each row's slot and the slots given to new requests are built on the
    host every time the batch changes: both reach the device through
    `stage_h2d_upload`, so the host does not wait for the target's forward,
    and a step with the same rows uploads nothing."""
    install_settings(monkeypatch, dfly_skip_drafts=True, dfly_memory=True)
    slots, k, rows, cpu = 3, 5, 4, torch.device("cpu")
    proposer = DFlyProposer.__new__(DFlyProposer)
    proposer.runner = SimpleNamespace(
        device=cpu,
        drafter=proposer,
        requests={"a", "b"},
        input_batch=SimpleNamespace(req_ids=["a", "b"]),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )
    proposer.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=slots)
    )
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    proposer._max_model_len = 100
    proposer._history = proposer._local = None
    proposer._rates = torch.empty(0)
    proposer._skip_below = torch.tensor(0.0)
    proposer._dump_states, proposer._tree_cut = False, None
    proposer._zero_draft_lengths_cache = {}
    proposer.reset_routing()
    cleared = []

    def clear_rows(history, local, new_slots):
        cleared.append(new_slots.tolist())
        return history, local

    # The device programs that read the uploads.
    monkeypatch.setattr(dfly_proposer, "_tpu_clear_rows", clear_rows)
    monkeypatch.setattr(
        dfly_proposer, "_tpu_memory_write", lambda *a: (*a[:2], *a[2:4])
    )
    block = k + 1
    zeros = torch.zeros(rows, dtype=torch.int32)
    chunk = SimpleNamespace(
        start_index=0,
        num_reqs=2,
        input_ids=zeros,
        position_ids=zeros,
        draft_lengths=zeros,
        attn_ctx=SimpleNamespace(query_start_loc=zeros, request_distribution=zeros),
    )
    args, inputs = (block, rows * block), (zeros,) * 7
    copies = h2d_copies("vllm_torchtpu/models/hy_v4_flash/dfly_proposer.py")

    route = proposer._route_inputs(chunk, None, args, inputs)

    # Two requests on the first two slots, then the scratch row's padding.
    assert route[-1].tolist() == [0, 1, slots, slots]
    assert cleared == [[0, 1, slots, slots]]
    assert copies.staged == [(rows,), (rows,)]
    assert copies.blocking == [] and copies.non_blocking == []
    # The host tensors stay alive until the runner's next fence.
    held = [host.tolist() for host, _ in proposer.runner._unfenced_h2d_sources]
    assert held == [[0, 1, slots, slots]] * 2

    assert proposer._route_inputs(chunk, None, args, inputs)[-1] is route[-1]
    assert copies.staged == [(rows,), (rows,)] and copies.blocking == []
