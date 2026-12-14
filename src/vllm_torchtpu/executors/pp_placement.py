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
"""Host placement of pipeline stages wider than one host.

A stage of more devices than a host has spans whole hosts, one placement-group
bundle each. torch_tpu compiles a stage's programs for a TPU subslice when the
stage's devices are all cores of a box of chips, and for the whole slice with
the stage's devices otherwise; which hosts make a box is not visible to Ray, so
hosts carry a group label (hosts of one group together fill a box of chips) and
a stage is built inside one group when it can be.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StageHosts:
    """The hosts of one pipeline stage, in the order its ranks fill them."""

    hosts: tuple[str, ...]
    # All hosts carry the same group label, so the stage fills a box of chips.
    one_group: bool


def plan_stage_hosts(
    *,
    pp_size: int,
    devices_per_stage: int,
    host_order: list[str],
    devices_per_host: dict[str, int],
    host_groups: dict[str, str],
    first_host: str | None,
) -> list[StageHosts]:
    """Assigns whole hosts to each pipeline stage, a stage inside one group.

    Args:
      pp_size: the number of stages.
      devices_per_stage: devices of one stage, a multiple of a host's.
      host_order: the slice's hosts in rank order (`ray.io/tpu-worker-id`).
      devices_per_host: each host's device count; every host has the same.
      host_groups: each labelled host's group. Hosts without a label are
        groups of their own.
      first_host: the host that leads stage 0 (the engine's), or None.

    Returns:
      One entry per stage, stage 0 first. Stages inside one group come before
      the others; the hosts left over from groups smaller than a stage are
      taken in `host_order`.

    Raises:
      ValueError: hosts of different sizes, a stage that is not a whole number
        of hosts, or too few hosts.
    """
    sizes = {devices_per_host[ip] for ip in host_order}
    if len(sizes) != 1:
        raise ValueError(
            f"Pipeline stages span whole hosts, but the hosts have different "
            f"device counts: {devices_per_host}."
        )
    per_host = sizes.pop()
    if devices_per_stage % per_host:
        raise ValueError(
            f"A pipeline stage of {devices_per_stage} devices is not a whole "
            f"number of hosts of {per_host} devices."
        )
    hosts_per_stage = devices_per_stage // per_host
    if pp_size * hosts_per_stage > len(host_order):
        raise ValueError(
            f"{pp_size} pipeline stages of {hosts_per_stage} hosts need "
            f"{pp_size * hosts_per_stage} hosts; the slice has {len(host_order)}."
        )
    if first_host is not None and first_host not in host_order:
        raise ValueError(
            f"The engine's host {first_host} is not among the slice's hosts "
            f"{host_order}."
        )

    groups: dict[tuple[str, str], list[str]] = {}
    for ip in host_order:
        label = host_groups.get(ip)
        key = ("group", label) if label else ("host", ip)
        groups.setdefault(key, []).append(ip)
    ordered = list(groups.items())
    if first_host is not None:
        # The engine's group first, the engine's host first in it.
        ordered.sort(key=lambda item: first_host not in item[1])
        hosts = ordered[0][1]
        hosts.remove(first_host)
        hosts.insert(0, first_host)

    in_group: list[StageHosts] = []
    leftover: list[str] = []
    for (kind, _), hosts in ordered:
        whole = len(hosts) - len(hosts) % hosts_per_stage if kind == "group" else 0
        for start in range(0, whole, hosts_per_stage):
            in_group.append(
                StageHosts(tuple(hosts[start : start + hosts_per_stage]), True)
            )
        leftover.extend(hosts[whole:])
    mixed = [
        StageHosts(tuple(leftover[start : start + hosts_per_stage]), False)
        for start in range(0, len(leftover) - hosts_per_stage + 1, hosts_per_stage)
    ]
    stages = in_group + mixed
    if first_host is not None:
        lead = next(i for i, stage in enumerate(stages) if first_host in stage.hosts)
        stages.insert(0, stages.pop(lead))
    return stages[:pp_size]
