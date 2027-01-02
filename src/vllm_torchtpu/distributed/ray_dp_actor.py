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
"""TPU entry points for Ray data-parallel engine actors."""

from vllm.config import VllmConfig
from vllm.v1.engine import core


def _setup_actor(vllm_config: VllmConfig) -> None:
    from vllm_torchtpu.distributed.engine_setup import setup_engine_core

    # Avoid a back-import while tpu_platform's registry callback
    # _install_ray_dp_actors imports this module to bind the classes below.
    from vllm_torchtpu.platforms import tpu_platform

    # The platform class is process-local. Restore EP device selection before
    # the upstream mixin assigns devices and dense actors collapse DP size.
    if tpu_platform._resolve_ray_dp_ep_device_control(vllm_config):
        tpu_platform.TpuPlatform._configure_ep_device_control()

    # Ray skips run_engine_core and the mp handshake that activates the platform.
    setup_engine_core(vllm_config, activate_platform=True)
    tpu_platform._register_tpu_kv_connectors()
    tpu_platform._register_tpu_weight_transfer_engines()


# Ray imports these classes by name in a fresh process. General plugins load
# inside EngineCore.__init__, too late to wrap the first actor's constructor.
class EngineCoreActor(core.EngineCoreActor):
    def __init__(self, vllm_config: VllmConfig, *args, **kwargs) -> None:
        _setup_actor(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)


class DPMoEEngineCoreActor(core.DPMoEEngineCoreActor):
    def __init__(self, vllm_config: VllmConfig, *args, **kwargs) -> None:
        _setup_actor(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)
