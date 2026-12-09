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
"""Exercise the complete ICI window protocol using real two-rank Gloo P2P."""

import datetime
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.distributed.kv_transfer.raiden.ici_transport import IciTransport


@pytest.fixture
def pair(tmp_path, request):
    role_size, shard_count = getattr(request, "param", (1, 1))
    size = 2 * role_size
    store = dist.FileStore(str(tmp_path / "rendezvous"), size)

    def connect(rank):
        return dist.ProcessGroupGloo(store, rank, size, datetime.timedelta(seconds=10))

    with ThreadPoolExecutor(max_workers=size) as pool:
        groups = list(pool.map(connect, range(size)))

    peers = []
    for rank in range(size):
        n = 31 + rank
        pools = [
            torch.arange(n * 2, dtype=torch.int32).reshape(n, 2),
            torch.arange(n * 3, dtype=torch.float32).reshape(n, 3),
            torch.arange(n * 4, dtype=torch.int32).reshape(n, 4) + 100,
        ]
        is_producer = rank < size // 2
        for tensor in pools:
            if is_producer:
                tensor.add_(rank * 1000)
            else:
                tensor.fill_(-1)
        manifest = SimpleNamespace(
            storages=pools,
            pools=[
                SimpleNamespace(
                    storage_index=i,
                    num_blocks=n,
                    layer_name=f"l{i}",
                    tag="kv",
                    base_offset_bytes=0,
                )
                for i in range(len(pools))
            ],
        )
        world = SimpleNamespace(
            store=store,
            group=groups[rank],
            rank=rank,
            engine_size=role_size,
            role_size=size // 2,
        )
        peers.append(
            IciTransport(
                world,
                manifest,
                "layout",
                rank % shard_count,
                shard_count,
                1,
                4,
                ("prefill", "p", rank // shard_count),
                is_producer,
                30,
                30,
            )
        )
    yield peers
    for group in groups:
        group.shutdown()


def _request(dst):
    return SimpleNamespace(
        uuid=17,
        source_req_id="prefill-id",
        src_job_name="prefill",
        src_engine_id="p",
        src_data_replica_idx=0,
        num_tokens=80,
        skip_tokens=4,
        local_block_ids=dst,
    )


def _reg():
    return {
        "prefill-id": SimpleNamespace(
            uuid=17,
            num_tokens=80,
            expiration_time=time.time() + 30,
            local_block_ids=tuple(range(20)),
        )
    }


def test_multichunk_mixed_dtype_suffix_and_retirement(pair):
    sender, receiver = pair
    dst = list(range(28, 9, -1))
    receiver.submit("decode-id", _request(dst))
    assert receiver.poll_receive(set()) == ([], [])
    assert sender.poll_send({}, set()) == []
    assert sender.poll_send(_reg(), set()) == []
    assert receiver.poll_receive(set()) == ([], [])
    assert sender.poll_send(_reg(), set()) == []  # first 16 pages
    assert receiver.poll_receive(set()) == ([], [])
    assert sender.poll_send(_reg(), set()) == ["prefill-id"]  # final three
    assert receiver.poll_receive(set()) == (["prefill-id"], [])
    assert sender.poll_send(_reg(), set()) == []
    for src, cache in zip(sender.mover.pools, receiver.mover.pools, strict=True):
        expected = torch.full_like(cache, -1)
        expected[dst] = src[1:20]
        assert torch.equal(cache, expected)
    facade = Mock()
    sender.retire("prefill-id", 17, facade)
    facade.cancel_request_blocks_if_unclaimed.assert_called_once_with(
        req_id="prefill-id", uuid=17
    )


@pytest.mark.parametrize("outcome", ["abort", "timeout", "released"])
def test_abandoned_receive_never_scatters_into_reused_blocks(pair, outcome):
    sender, receiver = pair
    receiver.submit("decode-id", _request(list(range(19))))
    assert receiver.poll_receive(set()) == ([], [])
    assert sender.poll_send(_reg(), set()) == []
    assert receiver.poll_receive(set()) == ([], [])  # irecvs posted
    if outcome != "released":
        if outcome == "timeout":
            receiver.loads["decode-id"].deadline = 0
        assert receiver.poll_receive(
            {"decode-id"} if outcome == "abort" else set()
        ) == ([], ["prefill-id"])
    for cache in receiver.mover.pools:
        cache.fill_(55)
    assert sender.poll_send({} if outcome == "released" else _reg(), set()) == []
    assert receiver.poll_receive(set()) == (
        [],
        ["prefill-id"] if outcome == "released" else [],
    )
    assert receiver.loads == {}
    assert all(torch.all(c == 55) for c in receiver.mover.pools)


def test_layout_mismatch_fails_before_posting_receive(pair):
    sender, receiver = pair
    receiver.signature = "incompatible"
    receiver.submit("decode-id", _request(list(range(19))))
    assert receiver.poll_receive(set()) == ([], [])
    assert sender.poll_send(_reg(), set()) == []
    assert receiver.poll_receive(set()) == ([], ["prefill-id"])
    assert receiver.loads == {}


def test_unresponsive_sender_requires_slice_restart(pair):
    sender, receiver = pair
    receiver.submit("decode-id", _request(list(range(19))))
    receiver.poll_receive(set())
    sender.poll_send(_reg(), set())
    receiver.poll_receive(set())
    assert receiver.poll_receive({"decode-id"}) == ([], ["prefill-id"])
    old = receiver.draining
    assert old is not None
    old.deadline = 0
    with pytest.raises(RuntimeError, match="Restart the slice workers"):
        receiver.poll_receive(set())
    assert receiver.draining is old

    # Allow Gloo to close without a pending operation.
    sender.poll_send(_reg(), set())
    assert receiver.poll_receive(set()) == ([], [])


@pytest.mark.parametrize("pair", [(2, 1)], indirect=True)
def test_decode_pulls_from_registered_source_replica(pair):
    first, second, decode, _ = pair
    dst = list(range(19))
    req = _request(dst)
    req.src_data_replica_idx = 1
    decode.submit("decode-id", req)
    for _ in range(3):
        assert decode.poll_receive(set()) == ([], [])
        assert first.poll_send(_reg(), set()) == []
        second.poll_send(_reg(), set())
    assert decode.poll_receive(set()) == (["prefill-id"], [])
    assert all(
        torch.equal(cache[dst], src[1:20])
        for cache, src in zip(decode.mover.pools, second.mover.pools, strict=True)
    )


@pytest.mark.parametrize("pair", [(2, 2)], indirect=True)
def test_matched_shards_retire_one_shared_registration(pair):
    # Exercise the transport contract without starting a sharded TPU model.
    source0, source1, decode0, decode1 = pair
    facade = Mock()
    for sender, receiver in ((source0, decode0), (source1, decode1)):
        dst = list(range(19))
        req = _request(dst)
        req.skip_tokens = 8
        req.num_tokens = 160
        regs = _reg()
        regs["prefill-id"].num_tokens = 160
        receiver.submit("decode-id", req)
        for _ in range(3):
            assert receiver.poll_receive(set()) == ([], [])
            sender.poll_send(regs, set())
        assert receiver.poll_receive(set()) == (["prefill-id"], [])
        for cache, src in zip(receiver.mover.pools, sender.mover.pools, strict=True):
            assert torch.equal(cache[dst], src[1:20])
        sender.retire("prefill-id", 17, facade)
        if sender is source0:
            facade.cancel_request_blocks_if_unclaimed.assert_not_called()
    facade.cancel_request_blocks_if_unclaimed.assert_called_once_with(
        req_id="prefill-id", uuid=17
    )


@pytest.mark.parametrize("pair", [(8, 2)], indirect=True)
def test_four_replicas_transfer_both_shards_to_different_decode_replicas(pair):
    # Reuse a UUID and local request ID across DP replicas to catch missing
    # replica identity in routing or retirement. Each pair of TP shards retires
    # its own registration, even while the other replicas have not stepped.
    for dp in (3, 0, 2, 1):
        facade = Mock()
        for shard in (1, 0):
            src = pair[dp * 2 + shard]
            dst = pair[8 + ((dp + 1) % 4) * 2 + shard]
            rows = list(range(21, 2, -1))
            request = _request(rows)
            request.src_data_replica_idx = dp
            request.skip_tokens = 8
            request.num_tokens = 157
            registrations = _reg()
            registrations["prefill-id"].num_tokens = request.num_tokens
            dst.submit("destination-id", request)
            for _ in range(3):
                assert dst.poll_receive(set()) == ([], [])
                src.poll_send(registrations, set())
            assert dst.poll_receive(set()) == (["prefill-id"], [])
            for source, cache in zip(src.mover.pools, dst.mover.pools, strict=True):
                expected = torch.full_like(cache, -1)
                expected[rows] = source[1:20]
                assert torch.equal(cache, expected)
            src.retire("prefill-id", request.uuid, facade)
            if shard == 1:
                facade.cancel_request_blocks_if_unclaimed.assert_not_called()
        facade.cancel_request_blocks_if_unclaimed.assert_called_once_with(
            req_id="prefill-id", uuid=request.uuid
        )


def test_out_of_bounds_source_block_drains_without_landing(pair):
    sender, receiver = pair
    ids = list(range(19))
    receiver.submit("decode-id", _request(ids))
    regs = _reg()
    regs["prefill-id"].local_block_ids = (0, 1000, *range(2, 20))
    for _ in range(2):
        assert receiver.poll_receive(set()) == ([], [])
        assert sender.poll_send(regs, set()) == []
    assert receiver.poll_receive(set()) == ([], ["prefill-id"])
    assert all(torch.all(t == -1) for t in receiver.mover.pools)


@pytest.mark.parametrize("pair", [(2, 2)], indirect=True)
def test_partial_shard_retirement_is_pruned_with_tombstone(pair):
    sender = pair[0]
    facade = Mock()
    sender._sent.add(("one", 17))
    key = sender._retirement_key("one", 17)
    sender.retire("one", 17, facade)
    facade.cancel_request_blocks_if_unclaimed.assert_not_called()
    assert sender.world.store.check([key])
    sender.forget_retirement("one", 17)
    assert not sender.world.store.check([key])


@pytest.mark.parametrize("pair", [(8, 2)], indirect=True)
def test_idle_producer_batches_mailbox_poll(pair):
    sender = pair[0]
    store = Mock(wraps=sender.world.store)
    sender.world.store = store
    assert sender.poll_send({}, set()) == []
    store.multi_get.assert_called_once()
    assert len(store.multi_get.call_args.args[0]) == 8
    store.check.assert_not_called()
    store.get.assert_not_called()


def test_native_tags_reused_only_after_cancel_drains(pair, monkeypatch):
    sender, receiver = pair
    recv = Mock(wraps=receiver.mover._recv)
    send = Mock(wraps=sender.mover._send)
    monkeypatch.setattr(receiver.mover, "_recv", recv)
    monkeypatch.setattr(sender.mover, "_send", send)

    req = _request(list(range(19)))
    receiver.submit("old", req)
    regs = _reg()
    receiver.poll_receive(set())
    sender.poll_send(regs, set())
    receiver.poll_receive(set())  # first receive posted
    assert receiver.poll_receive({"old"}) == ([], ["prefill-id"])
    req.source_req_id = "next"
    regs["next"] = regs["prefill-id"]
    receiver.submit("new", req)
    assert receiver.poll_receive(set()) == ([], [])
    assert recv.call_count == len(receiver.mover.groups)

    for _ in range(5):
        sender.poll_send(regs, set())
        done, failed = receiver.poll_receive(set())
        assert not failed
        if done:
            break
    assert done == ["next"]
    tags = list(range(len(receiver.mover.groups)))
    assert [c.args[2] for c in recv.call_args_list] == tags * 3
    assert [c.args[2] for c in send.call_args_list] == tags * 3
    for src, dst in zip(sender.mover.pools, receiver.mover.pools, strict=True):
        assert torch.equal(dst[:19], src[1:20])
