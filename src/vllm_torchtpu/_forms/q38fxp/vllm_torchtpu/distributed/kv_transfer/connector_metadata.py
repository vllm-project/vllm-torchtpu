# SPDX-License-Identifier: Apache-2.0
"""Scheduler->worker metadata contract shared by the TPU KV connectors.

These dataclasses are the connector-neutral request bookkeeping (what to
send, what to load) attached to scheduler output. They are used by both the
zmq/shm transport stack (zmq_shm_base) and the Raiden connector, so they
live here rather than inside either transport module.
"""

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata

ReqId = str


@dataclass
class SendMeta:
    uuid: int
    local_block_ids: list[int]
    # Unix timestamp in seconds, compared by workers on different hosts.
    expiration_time: float
    # Exact transfer extent for controller-planned PCP striping. Legacy send
    # paths leave this unset.
    num_tokens: int | None = None
    # Uniform-mamba-layout source state slots, one per mamba kv-cache group
    # ordinal (the block holding the final recurrent state); None for FA-only
    # Stage-3 models and all legacy paths.
    mamba_state_block_ids: list[int] | None = None
    # One block table per transferred kv-cache group, in Stage-3 transfer-plan
    # order. Only DSv4 sets it, because its groups page at different sizes;
    # single-group models leave it None and use local_block_ids.
    group_block_ids: list[list[int]] | None = None
    # The prompt token the producer dropped for the consumer to compute; a
    # prefill-only drafter seeds its boundary row with it.
    next_prompt_token_id: int | None = None
    # Published in the step that completes the prompt, ahead of the finish:
    # the worker registration starts finish_pending (no TTL, no status
    # probe) until finished_req_ids names the request.
    registered_ahead: bool = False


@dataclass
class LoadMeta:
    uuid: int
    local_block_ids: list[int] | None
    remote_block_ids: list[int] | None
    remote_host: str | list[str]
    remote_port: int | list[int]
    remote_side_channel_port: int | None = None
    # Whether the worker reports this load's completion to the scheduler as
    # finished_recving. False when this connector doesn't own the request's
    # load state (the request is not WAITING_FOR_REMOTE_KVS here, e.g. a full
    # local cache hit or delegation to another MultiConnector child), where a
    # report would trip the scheduler's assert or prematurely resume the
    # request.
    report_completion: bool = True
    # The scheduler rejected this load after allocation.
    fail_only: bool = False


@dataclass
class TPUConnectorMetadata(KVConnectorMetadata):
    reqs_to_send: dict[ReqId, SendMeta] = field(default_factory=dict)
    reqs_to_load: dict[ReqId, LoadMeta] = field(default_factory=dict)
    # Producer request id -> transfer uuid whose ahead-of-finish request-block
    # registration every pipeline stage retires.
    reqs_to_release: dict[ReqId, int] = field(default_factory=dict)

# EXOS_SENDMETA_CLOCK_PATCH
import time as _exos_cm_time
import vllm_torchtpu.distributed.utils as _exos_cm_du
def _exos_sendmeta_setstate(self, state):
    self.__dict__.update(state)
    _exp = float(getattr(self, 'expiration_time', 0.0) or 0.0)
    if 0 < _exp < 1e9:
        self.expiration_time = _exos_cm_time.perf_counter() + float(_exos_cm_du.get_p2p_wait_pull_timeout())
SendMeta.__setstate__ = _exos_sendmeta_setstate
