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
"""Step-driven, receiver-initiated KV transfer between paired slice ranks."""

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from vllm_torchtpu.distributed.kv_transfer.raiden.ici_mover import IciPageMover
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclass
class _Load:
    source: str
    message: dict
    blocks: list[int]
    deadline: float
    peer: int | None = None
    offset: int = 0
    seq: int = 0
    receive: tuple | None = None


class IciTransport:
    """One outstanding chunk per consumer. All device work runs between forwards."""

    def __init__(
        self,
        world,
        manifest,
        fingerprint: str,
        shard: int,
        dcp: int,
        interleave: int,
        page_size: int,
        producer: tuple[str, str, int],
        is_producer: bool,
        registration_timeout: float,
        transfer_timeout: float,
    ):
        pools = []
        layout = []
        seen = set()
        for pool in manifest.pools:
            tensor = manifest.storages[pool.storage_index]
            if tensor.shape[0] != pool.num_blocks or pool.base_offset_bytes != 0:
                raise ValueError("ICI requires block-major GLM pools")
            if pool.storage_index not in seen:
                seen.add(pool.storage_index)
                pools.append(tensor)
            layout.append(
                (
                    pool.tag,
                    pool.layer_name,
                    pool.storage_index,
                    str(tensor.dtype),
                    tuple(tensor.shape[1:]),
                )
            )
        if not pools:
            raise ValueError("ICI requires at least one live KV pool")
        self.world = world
        self.mover = IciPageMover(pools, world.group)
        self.shard = shard
        self.signature = hashlib.sha256(
            json.dumps(
                (
                    fingerprint,
                    layout,
                    shard,
                    dcp,
                    interleave,
                    page_size,
                    self.mover.chunk,
                )
            ).encode()
        ).hexdigest()
        self.capacity = min(p.shape[0] for p in pools)
        self.transfer_shards = dcp
        self.page_tokens = page_size * dcp
        self.producer = list(producer)
        self.registration_timeout = registration_timeout
        self.transfer_timeout = transfer_timeout
        self.loads: dict[str, _Load] = {}
        self.active: str | None = None
        self.draining: _Load | None = None
        self.sequence = 0
        self.served: dict[int, int] = {}
        self._consumer_mailboxes = []
        if is_producer:
            for peer in range(world.role_size, 2 * world.role_size):
                mailbox = f"raiden/ici/{peer}/{world.rank}"
                world.store.compare_set(mailbox, "", "{}")
                self._consumer_mailboxes.append(mailbox)
            key = self._source_key(self.producer)
            assigned = world.store.compare_set(key, "", str(world.rank))
            if int(assigned) != world.rank:
                raise ValueError("ICI producers must have unique Raiden identities")
        self._sent: set[tuple[str, int]] = set()
        self._last_shard: set[tuple[str, int]] = set()

    def submit(self, dest: str, meta) -> None:
        blocks = list(meta.local_block_ids)
        self.loads[dest] = _Load(
            source=meta.source_req_id,
            blocks=blocks,
            deadline=time.monotonic() + self.registration_timeout,
            message=dict(
                req=meta.source_req_id,
                uuid=meta.uuid,
                sig=self.signature,
                producer=[
                    meta.src_job_name,
                    meta.src_engine_id,
                    meta.src_data_replica_idx,
                ],
                num_tokens=meta.num_tokens,
                skip=meta.skip_tokens,
                pages=len(blocks),
            ),
        )

    def _source_key(self, producer: list) -> str:
        return f"raiden/ici/source/{json.dumps([producer, self.shard])}"

    def _write(self, peer: int, message: dict) -> None:
        self.world.store.set(
            f"raiden/ici/{self.world.rank}/{peer}", json.dumps(message)
        )

    def _read(self, peer: int) -> dict:
        key = f"raiden/ici/{peer}/{self.world.rank}"
        if self.world.store.check([key]):
            return json.loads(self.world.store.get(key))
        return {}

    def _post(self, load: _Load, offset: int | None) -> None:
        assert load.peer is not None
        self.sequence += 1
        load.seq = self.sequence
        msg = dict(load.message, seq=load.seq, offset=offset)
        if offset is not None:
            # Native receive publishes fresh device descriptors before it
            # returns. Reuse one tag per dtype and physical pair: the control
            # sequence is advertised only after posting, and the next chunk
            # cannot start until the previous work (including a cancel) drains.
            load.receive = self.mover.receive(load.peer)
        self._write(load.peer, msg)

    def _error(self, msg: dict, reg) -> str | None:
        if msg["sig"] != self.signature:
            return "ICI peers have different cache layouts"
        if msg["producer"] != self.producer:
            return "ICI source job, engine or replica does not match"
        if reg is None or reg.uuid != msg["uuid"]:
            return "ICI source registration missing or retired"
        if reg.num_tokens != msg["num_tokens"]:
            return "ICI source token count does not match"
        skip, pages = msg["skip"], msg["pages"]
        if (
            skip < 0
            or skip % self.page_tokens
            or pages <= 0
            or skip // self.page_tokens + pages != len(reg.local_block_ids)
        ):
            return "ICI prefix or destination extent does not match"
        return None

    def poll_send(self, registrations: dict, retired) -> list[str]:
        finished = []
        # A single round trip per poll across all consumers. Mailboxes exist
        # before the producer advertises its rank, so multi_get cannot wait for
        # an idle consumer to send its first request.
        messages = self.world.store.multi_get(self._consumer_mailboxes)
        for peer, raw in enumerate(messages, start=self.world.role_size):
            msg = json.loads(raw)
            if msg and msg["seq"] > self.served.get(peer, 0):
                finished.extend(self._serve(peer, msg, registrations, retired))
        return finished

    def _serve(self, peer: int, msg: dict, registrations: dict, retired) -> list[str]:
        req = msg["req"]
        reg = registrations.get(req)
        offset = msg["offset"]
        if (
            req in retired
            or (req, msg["uuid"]) in self._sent
            or (reg is not None and reg.expiration_time <= time.time())
        ):
            reg = None
        elif offset is None and reg is None:
            # Decode may submit before the producer's D5 registration arrives.
            return []
        error = self._error(msg, reg)
        finished = False
        if offset is not None:
            blocks = ()
            if error is None:
                assert reg is not None
                if not 0 <= offset < msg["pages"]:
                    error = "ICI chunk offset outside requested suffix"
                else:
                    start = msg["skip"] // self.page_tokens + offset
                    blocks = reg.local_block_ids[start : start + self.mover.chunk]
                    if min(blocks) < 0 or max(blocks) >= self.capacity:
                        blocks = ()
                        error = "ICI registered source block outside the cache pool"
                    else:
                        finished = offset + len(blocks) == msg["pages"]
            # Once posted, receives must always be drained. Send errors are fatal
            # to the group because some dtype transfers may already be in flight.
            self.mover.send(peer, blocks)
        self._write(peer, dict(seq=msg["seq"], error=error))
        self.served[peer] = msg["seq"]
        if finished:
            self._sent.add((req, msg["uuid"]))
            logger.info(
                "Raiden ICI send complete req_id=%s uuid=%s peer=%d pages=%d",
                req,
                msg["uuid"],
                peer,
                msg["pages"],
            )
            return [req]
        return []

    def poll_receive(self, cancelled: set[str]) -> tuple[list[str], list[str]]:
        now = time.monotonic()
        failed, done = [], []
        for dest, load in list(self.loads.items()):
            if dest not in cancelled and now < load.deadline:
                continue
            failed.append(load.source)
            logger.warning("ICI load cancelled or timed out req_id=%s", load.source)
            if load.receive is not None:
                # The peer can only write staging memory. Keep it and all work
                # handles until the peer acknowledges, then discard the bytes.
                load.deadline = now + self.transfer_timeout
                self.draining = load
            del self.loads[dest]
            if dest == self.active:
                self.active = None
        if self.draining is not None:
            old = self.draining
            assert old.peer is not None and old.receive is not None
            if self._read(old.peer).get("seq") != old.seq:
                if now >= old.deadline:
                    raise RuntimeError(
                        f"ICI peer {old.peer} did not drain cancelled transfer "
                        f"{old.source}. Restart the slice workers together."
                    )
                return done, failed
            for work in old.receive[0]:
                work.wait()
            self.draining = None
        if self.active is None and self.loads:
            dest, load = next(iter(self.loads.items()))
            if (
                not load.blocks
                or len(set(load.blocks)) != len(load.blocks)
                or min(load.blocks) < 0
                or max(load.blocks) >= self.capacity
            ):
                del self.loads[dest]
                return done, failed + [load.source]
            key = self._source_key(load.message["producer"])
            if not self.world.store.check([key]):
                return done, failed
            load.peer = int(self.world.store.get(key))
            if not 0 <= load.peer < self.world.role_size:
                raise RuntimeError(
                    f"ICI source maps to invalid producer rank {load.peer}"
                )
            self.active = dest
            self._post(load, None)
        if self.active is None:
            return done, failed
        load = self.loads[self.active]
        assert load.peer is not None
        reply = self._read(load.peer)
        if reply.get("seq") != load.seq:
            return done, failed
        error = reply["error"]
        if load.receive is not None:
            works, buffers = load.receive
            for work in works:
                work.wait()
            if error is None:
                blocks = load.blocks[load.offset : load.offset + self.mover.chunk]
                self.mover.scatter(buffers, blocks)
                load.offset += len(blocks)
            load.receive = None
        if not error and load.offset < len(load.blocks):
            self._post(load, load.offset)
            load.deadline = now + self.transfer_timeout
            return done, failed
        if error:
            logger.warning("ICI load failed req_id=%s: %s", load.source, error)
            failed.append(load.source)
        else:
            logger.info(
                "Raiden ICI receive complete req_id=%s uuid=%s peer=%d pages=%d",
                load.source,
                load.message["uuid"],
                load.peer,
                load.offset,
            )
            done.append(load.source)
        del self.loads[self.active]
        self.active = None
        return done, failed

    def sent(self, req: str, uuid: int) -> bool:
        return (req, uuid) in self._sent

    def _retirement_key(self, req: str, uuid: int) -> str:
        return f"raiden/ici/sent/{json.dumps([self.producer, uuid, req])}"

    def forget_retirement(self, req: str, uuid: int) -> None:
        # A successful shard can be the only arrival if its sibling expired
        # or was cancelled. Drop that partial count with the D5 tombstone.
        if self.transfer_shards > 1:
            self.world.store.delete_key(self._retirement_key(req, uuid))

    def retire(self, req: str, uuid: int, facade: Any) -> None:
        # D5 was registered but native start_transfer never claimed it. Retire
        # only after every source shard has waited for its last send.
        key = self._retirement_key(req, uuid)
        identity = (req, uuid)
        if (
            identity not in self._last_shard
            and self.world.store.add(key, 1) == self.transfer_shards
        ):
            self._last_shard.add(identity)
        if identity in self._last_shard:
            if not facade.cancel_request_blocks_if_unclaimed(req_id=req, uuid=uuid):
                raise RuntimeError(
                    f"ICI registration {req} uuid={uuid} is already claimed. "
                    "Restart the slice workers together."
                )
            self.world.store.delete_key(key)
            self._last_shard.remove(identity)
        self._sent.remove(identity)
