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
request that names an engine to that engine whatever its load. The engines of
a data-parallel decode server step in lockstep, so the engine with the most
decode streams sets every engine's step time; a router that keeps a request on
the engine holding its prefix until that engine is far ahead of the others
slows the whole server.

With VLLM_TPU_DP_DECODE_RANK_SLACK=N, a request that names an engine and loads
its KV from a prefill server goes to that engine only while the engine's
waiting plus running requests exceed the least loaded engine's by at most N;
otherwise the request drops its name and the front end's own choice picks its
engine (vLLM's balancer, or the choices of core/dp_prompt_backlog.py and
core/dp_prefix_affinity.py when they are on). vLLM's balancer counts each of its
picks as one request per API server and starts each server's scan at another
engine, so the API servers, which all read the same snapshot, spread the
requests they release instead of all sending them to the least loaded engine.
A released request pulls its KV from the prefill server as any other does; it
gives up only the named engine's prefix cache, so it pulls the part of the
prompt that engine held. Requests that compute their own prompt keep the named
engine: there the name is a prefix cache pin.

The loads are the ones this API server's client sees: the coordinator's last
[waiting, running] snapshot of every engine, plus the requests this client has
sent since that snapshot. Requests other API servers sent since the snapshot
are not counted, so N absorbs that staleness as well as the slack itself.
"""

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LOG_EVERY_REQUESTS = 500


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


class SlackStats:
    def __init__(self) -> None:
        self.requests = 0
        self.moved = 0

    def log(self) -> None:
        logger.info(
            "dp decode rank slack: %d requests named an engine and load remote "
            "KV, %d released to the balancer",
            self.requests,
            self.moved,
        )


def make_router(stock, slack: int):
    """A get_core_engine_for_request that honours a KV-loading request's
    named engine only within `slack` requests of the least loaded engine,
    and otherwise lets `stock` pick as for a request that names none."""
    stats = SlackStats()

    def get_core_engine_for_request(self, request):
        rank = request.data_parallel_rank
        if (
            rank is None
            or request.request_id in self.reqs_in_flight
            or not loads_remote_kv(request)
        ):
            return stock(self, request)

        counts = self.lb_engines
        loads = [waiting + running for waiting, running, _ in counts]
        least = min(loads)
        stats.requests += 1
        if loads[rank] - least > slack:
            request.data_parallel_rank = None
            stats.moved += 1
        else:
            # The stock choice does not count a request that names its engine.
            counts[rank][0] += 1
        if stats.requests % LOG_EVERY_REQUESTS == 0:
            stats.log()
        return stock(self, request)

    # pyrefly: ignore[missing-attribute]
    get_core_engine_for_request.decode_rank_slack_stats = stats
    return get_core_engine_for_request


def install(slack: int) -> None:
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    stock = DPLBAsyncMPClient.get_core_engine_for_request
    if hasattr(stock, "decode_rank_slack_stats"):
        return
    DPLBAsyncMPClient.get_core_engine_for_request = make_router(stock, slack)
    logger.info(
        "dp decode rank slack: a request that loads remote KV keeps its named "
        "engine while that engine is within %d requests of the least loaded",
        slack,
    )


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    if envs.VLLM_TPU_DP_DECODE_RANK_SLACK is not None:
        install(envs.VLLM_TPU_DP_DECODE_RANK_SLACK)
