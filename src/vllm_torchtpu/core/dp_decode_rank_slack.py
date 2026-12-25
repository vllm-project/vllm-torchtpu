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
"""Data-parallel engine choice for P/D decode requests that name an engine.

A P/D router sends each decode request with the X-data-parallel-rank header,
and vLLM's front end (DPLBAsyncMPClient.get_core_engine_for_request) sends a
request that names an engine to that engine. The engines of a data-parallel
decode server step in lockstep, so the engine with the most decode streams
sets every engine's step; and an engine pulls from the prefill server only the
part of the prompt its prefix cache does not hold, which the step also pays
for. Both depend on where the router puts each request, from a view it keeps
itself.

With VLLM_TPU_DP_DECODE_RANK_SLACK=N, the front end places a request that names
an engine and loads its KV from a prefill server itself, among the engines
whose in-flight requests exceed the least loaded engine's by at most N:

* the engine that took the longest prefix of this prompt (hashed at every
  CHUNK_TOKENS, a size of its own, by dp_prefix_affinity.py's boundary_hashes),
  the named engine if it is one of those, else the least loaded of them;
* with no such engine, the named engine if it is the least loaded, else a least
  loaded engine (ties taken in turn).

The request then names the engine it runs on. The API servers of one decode
server share what this needs through a file in SHM_DIR (SharedPlacement): each
server's in-flight requests per engine, which vLLM's client already counts
exactly, written by that server when it sends or finishes a request; and a
table from prefix hashes to the engines that took them. The loads are thus the
same exact counts on every server, not the coordinator's snapshot, which is up
to 100 ms old and the same on every server, so that servers acting on it in
the same window send requests to the same engine. Requests that compute their
own prompt keep the named engine: there the name is a prefix cache pin.
"""

import atexit
import contextlib
import hashlib
import mmap
import os
from array import array

from vllm_torchtpu.core.dp_prefix_affinity import boundary_hashes
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

CHUNK_TOKENS = 4096
TABLE_SLOTS = 1 << 20
MAX_ENGINES = 64  # an engine is one bit of a table slot's uint64 mask
SHM_DIR = "/dev/shm"
FILE_PREFIX = "vllm_tpu_dp_decode."
LOG_EVERY_REQUESTS = 500
_KEY_MASK = (1 << 64) - 1


def loads_remote_kv(request) -> bool:
    """Whether the request carries KV-transfer params for a remote prefill.

    The same test as core/admit_off.py's starts_remote_load: the TPU
    connector's producer params carry no ``do_remote_prefill``, so only an
    explicit False rules a request out.
    """
    extra_args = request.sampling_params and request.sampling_params.extra_args
    params = extra_args.get("kv_transfer_params") if extra_args else None
    return (
        isinstance(params, dict)
        and bool(params)
        and params.get("do_remote_prefill", True) is not False
    )


def prefix_keys(token_ids) -> list[int]:
    """Nonzero 64-bit keys of the prompt's CHUNK_TOKENS boundaries, shortest first."""
    return [(h & _KEY_MASK) | 1 for h in boundary_hashes(token_ids, CHUNK_TOKENS)]


def _remove_stale_files(directory: str) -> None:
    """Delete the files of front ends whose launching process has exited."""
    with contextlib.suppress(FileNotFoundError):
        for name in os.listdir(directory):
            if not name.startswith(FILE_PREFIX):
                continue
            pid = name[len(FILE_PREFIX) :].split(".", 1)[0]
            if not pid.isdigit():
                continue
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(os.path.join(directory, name))
            except PermissionError:
                pass  # alive, another user's


def _unlink(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


class SharedPlacement:
    """What the API servers of one front end share, in one file of SHM_DIR:
    an int32 row per server with its in-flight requests per engine (written
    only by that server) and TABLE_SLOTS slots of (prefix key, engine bit
    mask), one slot per key by its hash; a new key takes the slot over. Writes
    are not atomic across processes: a torn slot misleads one choice, which the
    slack still bounds."""

    def __init__(self, path: str, num_clients: int, num_engines: int):
        self.num_clients, self.num_engines = num_clients, num_engines
        rows_bytes = num_clients * num_engines * 4
        rows_bytes += -rows_bytes % 8
        size = rows_bytes + TABLE_SLOTS * 16
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size != size:
                os.ftruncate(fd, size)
            # Pages first touched through the map would raise SIGBUS on a full
            # tmpfs; allocated here, a full one fails at the first request.
            os.posix_fallocate(fd, 0, size)
            self._map = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        view = memoryview(self._map)
        self.rows = view[: num_clients * num_engines * 4].cast("i")
        self.table = view[rows_bytes:].cast("Q")

    @classmethod
    def for_client(cls, client) -> "SharedPlacement":
        """The state every API server of `client`'s front end opens: named by
        the launching process and the front end's stats address."""
        _remove_stale_files(SHM_DIR)
        num_clients, num_engines = client.client_count, len(client.core_engines)
        if num_engines > MAX_ENGINES:
            raise ValueError(
                f"VLLM_TPU_DP_DECODE_RANK_SLACK supports at most {MAX_ENGINES} "
                f"data-parallel engines per front end, not {num_engines}; unset it"
            )
        tag = f"{client.stats_update_address}|{num_clients}|{num_engines}"
        digest = hashlib.blake2b(tag.encode(), digest_size=8).hexdigest()
        path = os.path.join(SHM_DIR, f"{FILE_PREFIX}{os.getppid()}.{digest}")
        state = cls(path, num_clients, num_engines)
        # The servers of a front end exit together; a parent that outlives the
        # front end (one API server: the shell) would otherwise keep the file.
        atexit.register(_unlink, path)
        state.publish(client)
        # Every API server of a front end must name the same file; one that
        # does not balances on its own requests alone.
        logger.info(
            "dp decode rank slack: API server %d of %d shares %s",
            client.client_index,
            num_clients,
            path,
        )
        return state

    def publish(self, client) -> None:
        """Write `client`'s in-flight requests per engine into its row."""
        start = client.client_index * self.num_engines
        self.rows[start : start + self.num_engines] = array(
            "i", [client.engine_inflight[engine] for engine in client.core_engines]
        )

    def loads(self) -> list[int]:
        rows, n = self.rows, self.num_engines
        return [sum(rows[c * n + e] for c in range(self.num_clients)) for e in range(n)]

    def holders(self, keys: list[int], candidates: int) -> int:
        """Bit mask of the `candidates` engines that took the longest of `keys`
        any of them took; 0 if none."""
        table = self.table
        for key in reversed(keys):
            slot = 2 * ((key >> 1) % TABLE_SLOTS)  # bit 0 is always set
            if table[slot] == key and (mask := table[slot + 1] & candidates):
                return mask
        return 0

    def record(self, keys: list[int], engine: int) -> None:
        table, bit = self.table, 1 << engine
        for key in keys:
            slot = 2 * ((key >> 1) % TABLE_SLOTS)  # bit 0 is always set
            if table[slot] == key:
                table[slot + 1] |= bit
            else:
                table[slot + 1] = bit
                table[slot] = key


def choose(named: int, loads: list[int], holders_of, slack: int, turn: int) -> int:
    """The engine for a request that names `named`; `holders_of(candidates)`
    gives the bit mask of the candidate engines that hold its longest prefix."""
    least = min(loads)
    candidates = 0
    for engine, load in enumerate(loads):
        if load - least <= slack:
            candidates |= 1 << engine
    holders = holders_of(candidates)
    if holders:
        if holders >> named & 1:
            return named
        return min(
            (e for e in range(len(loads)) if holders >> e & 1),
            key=lambda e: (loads[e], e),
        )
    if loads[named] == least:
        return named
    tied = [e for e, load in enumerate(loads) if load == least]
    return tied[turn % len(tied)]


class PlacementStats:
    def __init__(self) -> None:
        self.requests = 0
        self.moved = 0

    def log(self) -> None:
        logger.info(
            "dp decode rank slack: %d requests named an engine and load remote "
            "KV, %d placed on another engine",
            self.requests,
            self.moved,
        )


def make_router(stock, slack: int):
    """A get_core_engine_for_request that places a KV-loading request that
    names an engine by prefix and load (module docstring), then lets `stock`
    record it; every other request goes to `stock` as it is."""
    stats = PlacementStats()

    def get_core_engine_for_request(self, request):
        state = self.__dict__.get("_decode_placement")
        if state is None or state.num_engines != len(self.core_engines):
            # First request, or elastic EP changed the engines: the file is
            # named by their count.
            state = self._decode_placement = SharedPlacement.for_client(self)
        named = request.data_parallel_rank
        if (
            named is None
            or request.request_id in self.reqs_in_flight
            or not loads_remote_kv(request)
        ):
            engine = stock(self, request)
            state.publish(self)
            return engine

        keys = prefix_keys(request.prompt_token_ids or ())
        rank = choose(
            named,
            state.loads(),
            lambda candidates: state.holders(keys, candidates),
            slack,
            stats.moved,
        )
        stats.requests += 1
        if rank != named:
            stats.moved += 1
            request.data_parallel_rank = rank
        engine = stock(self, request)
        state.record(keys, rank)
        state.publish(self)
        if stats.requests % LOG_EVERY_REQUESTS == 0:
            stats.log()
        return engine

    # pyrefly: ignore[missing-attribute]
    get_core_engine_for_request.decode_rank_slack_stats = stats
    return get_core_engine_for_request


def make_output_handler(stock):
    """A process_engine_outputs that also writes the client's row once its
    finished requests are counted out."""

    async def process_engine_outputs(self, outputs):
        await stock(self, outputs)
        state = self.__dict__.get("_decode_placement")
        if outputs.finished_requests and state is not None:
            state.publish(self)

    return process_engine_outputs


def install(slack: int) -> None:
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    stock = DPLBAsyncMPClient.get_core_engine_for_request
    if hasattr(stock, "decode_rank_slack_stats"):
        return
    DPLBAsyncMPClient.get_core_engine_for_request = make_router(stock, slack)
    # vLLM reads the handler off the class when the client's output task
    # starts, after this install.
    DPLBAsyncMPClient.process_engine_outputs = staticmethod(
        make_output_handler(DPLBAsyncMPClient.process_engine_outputs)
    )
    logger.info(
        "dp decode rank slack: a request that loads remote KV goes to the "
        "engine holding its longest prefix among those within %d requests of "
        "the least loaded",
        slack,
    )


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    if envs.VLLM_TPU_DP_DECODE_RANK_SLACK is not None:
        install(envs.VLLM_TPU_DP_DECODE_RANK_SLACK)
