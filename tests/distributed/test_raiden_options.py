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
"""The Raiden connector's start-up option check stays light.

``TpuPlatform.check_and_update_config`` runs it in the process that builds
the engine's config, the API server of ``vllm serve`` included, so it must
not load the connector module or the model runner there.
"""

import json
import os
import subprocess
import sys

_HEAVY = (
    "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
    "vllm_torchtpu.runner.tpu_runner",
    "vllm_torchtpu.offload.raiden_connector",
)
_TC = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"

# Runs in a fresh interpreter: imports the check, runs it on a prefill leg's
# multi-connector (an offloading child, a TPURaidenConnector child with
# async_register, a TPUConnector child with its Raiden backend on), which it
# accepts, and on a decode child with async_register, which it refuses; and
# reports which of the heavy modules are loaded at each point.
_PROBE = f"""
import json, sys
from types import SimpleNamespace
from vllm.config import KVTransferConfig
heavy = {_HEAVY!r}
loaded = lambda: [m for m in heavy if m in sys.modules]
seen = {{"before": loaded()}}
from vllm_torchtpu.distributed.kv_transfer.raiden_options import (
    check_raiden_connector_options,
)
seen["import"] = loaded()
child = lambda name, module, role, extra: {{
    "kv_connector": name, "kv_connector_module_path": module,
    "kv_role": role, "kv_connector_extra_config": extra,
}}
transfer = KVTransferConfig(**child(
    "TPUMultiConnector",
    "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
    "kv_producer",
    {{"connectors": [
        child("TPURaidenOffloadingConnector",
              "vllm_torchtpu.offload.raiden_connector", "kv_both", {{}}),
        child("TPURaidenConnector", "{_TC}", "kv_producer",
              {{"async_register": True}}),
        child("TPUConnector", "{_TC}", "kv_producer",
              {{"use_raiden_connector": True}}),
    ]}},
))
engine = lambda transfer: SimpleNamespace(
    kv_transfer_config=transfer,
    model_config=SimpleNamespace(architecture=None),
    parallel_config=SimpleNamespace(pipeline_parallel_size=1),
)
check_raiden_connector_options(engine(transfer))
consumer = KVTransferConfig(**child(
    "TPUMultiConnector",
    "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
    "kv_both",
    {{"connectors": [child("TPURaidenConnector", "{_TC}", "kv_consumer",
                           {{"async_register": True}})]}},
))
try:
    check_raiden_connector_options(engine(consumer))
    seen["refused"] = False
except ValueError as error:
    seen["refused"] = "applies to a KV producer" in str(error)
seen["check"] = loaded()
print(json.dumps(seen))
"""


def test_the_start_up_check_loads_neither_the_connector_nor_the_runner():
    """Importing raiden_options and running the check on P/D legs leaves the
    connector, the model runner and the offloading connector unloaded; the
    check still reads the children (it refuses the decode child's option)."""
    env = dict(os.environ, TPU_KV_RESHARD_TRANSPORT="raiden")
    for name in (
        "TPU_RAIDEN_DSV4_ADMISSION",
        "TPU_RAIDEN_GLM_ADMISSION",
        "TPU_RAIDEN_KIMIK3_ADMISSION",
        "TPU_RAIDEN_ASYNC_COMPLETE",
        "TPU_RAIDEN_COMPLETE_SLOW_MS",
    ):
        env.pop(name, None)
    run = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    seen = json.loads(run.stdout.strip().splitlines()[-1])
    assert seen == {"before": [], "import": [], "refused": True, "check": []}
