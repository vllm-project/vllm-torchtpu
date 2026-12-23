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
"""Ray TorchTPU rendezvous overrides from ``tpu_ray_rendezvous``::

    --additional-config
    '{"tpu_ray_rendezvous": {"master_addr": "10.0.0.9", "master_port": 12345}}'

Kept out of the TPU compile-cache key (``HASH_IGNORED_ADDITIONAL_CONFIG_KEYS``)
because it selects launch-time rendezvous endpoints only. Every field uses a
concrete class annotation so ``config_section.get`` can validate types directly.
"""

import dataclasses
from typing import Any

from vllm_torchtpu import config_section, envs
from vllm_torchtpu.additional_config_sections import TPU_RAY_RENDEZVOUS_KEY

SECTION = TPU_RAY_RENDEZVOUS_KEY


@dataclasses.dataclass(frozen=True)
class RayRendezvousOptions:
    """``additional_config["tpu_ray_rendezvous"]``."""

    master_addr: str = ""
    master_port: int = 0


def get(vllm_config: Any) -> RayRendezvousOptions:
    """Return the validated ``tpu_ray_rendezvous`` section."""
    if vllm_config is None:
        return RayRendezvousOptions()
    opts = config_section.get(RayRendezvousOptions, SECTION, vllm_config)
    if opts.master_addr:
        stripped = opts.master_addr.strip()
        if not stripped:
            raise ValueError(
                f"additional_config.{SECTION}.master_addr must not be blank, "
                f"got {opts.master_addr!r}"
            )
        if stripped != opts.master_addr:
            opts = dataclasses.replace(opts, master_addr=stripped)
    if opts.master_port != 0 and not (1 <= opts.master_port <= 65535):
        raise ValueError(
            f"additional_config.{SECTION}.master_port must be in 1..65535 "
            f"(or 0 to auto-select), got {opts.master_port!r}"
        )
    return opts


def validate(
    vllm_config: Any, *, require_ray_backend: bool = True
) -> RayRendezvousOptions:
    """Validate ``tpu_ray_rendezvous`` against backend and parallel config."""
    opts = get(vllm_config)
    if (opts.master_addr or opts.master_port) and vllm_config is not None:
        if require_ray_backend and envs.TPU_MULTIHOST_BACKEND != "ray":
            raise ValueError(
                f"additional_config.{SECTION} requires "
                f"TPU_MULTIHOST_BACKEND=ray (got {envs.TPU_MULTIHOST_BACKEND!r})."
            )
        from vllm_torchtpu.utils import get_dp_size

        dp_size = get_dp_size(vllm_config.parallel_config)
        if dp_size > 1:
            raise ValueError(
                f"additional_config.{SECTION} is not supported with "
                f"data_parallel_size={dp_size} (> 1): Ray DP derives the "
                "shared slice rendezvous from host_order[0] and "
                "TORCH_TPU_DP_MASTER_PORT."
            )
    return opts
