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
"""Single-host Ray DP serving with the multiprocessing TPU executor."""

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
import uuid

import httpx
import psutil
import pytest
from prometheus_client.parser import text_string_to_metric_families
from tpu_release import wait_for_tpu_release
from vllm.utils.network_utils import get_open_port

_MODEL = "Qwen/Qwen3-0.6B"
_STARTUP_SECONDS = 400


async def _exercise_server(server: subprocess.Popen, port: int) -> None:
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        deadline = time.monotonic() + _STARTUP_SECONDS
        while time.monotonic() < deadline:
            assert server.poll() is None, f"Server exited with {server.returncode}"
            try:
                if (await client.get("/health", timeout=2)).is_success:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(1)
        else:
            pytest.fail("Ray DP server did not become ready")

        # Route explicitly so both actors see the shared prefix even if one
        # finishes compiling earlier than its peer.
        payload = {
            "model": _MODEL,
            "prompt": "The capital of France is Paris. " * 48
            + "The capital of France is",
            "temperature": 0,
            "max_tokens": 16,
        }
        responses = await asyncio.gather(
            *(
                client.post(
                    "/v1/completions",
                    headers={"X-data-parallel-rank": str(i % 2)},
                    json=payload,
                    timeout=None,
                )
                for i in range(8)
            )
        )
        for response in responses:
            response.raise_for_status()
            assert response.json()["choices"][0]["text"].strip()

        metrics = await client.get("/metrics")
        metrics.raise_for_status()
        engines = {
            sample.labels["engine"]
            for family in text_string_to_metric_families(metrics.text)
            for sample in family.samples
            if sample.name == "vllm:request_success_total" and sample.value > 0
        }
        assert engines == {"0", "1"}


def _server_processes(token: str) -> list[psutil.Process]:
    # Local Ray children inherit the launch token even if they start a new
    # session or are reparented when the driver exits.
    processes = []
    for pid in psutil.pids():
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            process = psutil.Process(pid)
            if process.environ().get("RAY_DP_TEST_TOKEN") == token:
                processes.append(process)
    return processes


def _force_cleanup(server: subprocess.Popen, token: str) -> None:
    if server.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)
    # Rescan in case a worker was spawned while its parent was being killed.
    deadline = time.monotonic() + 5
    while processes := _server_processes(token):
        for process in processes:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        server.poll()
        if time.monotonic() >= deadline:
            pytest.fail(f"Ray DP processes survived cleanup: {processes}")
        time.sleep(0.1)
    server.wait(timeout=5)
    wait_for_tpu_release(timeout=20)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
def test_ray_dp_serve(local_tpu_chip_count, tmp_path):
    if (
        local_tpu_chip_count < 4
        or "," in os.getenv("TPU_WORKER_HOSTNAMES", "")
        or int(os.getenv("TPU_NUM_HOSTS", "1")) > 1
    ):
        pytest.skip("Ray DP=2 × TP=2 requires at least four chips on one host")

    # psutil reads /proc PIDs and signals them in the current PID namespace.
    # Nested namespaces can assign the same numeric PID at multiple levels.
    with open("/proc/self/status") as status:
        nspid = next(
            (line.split()[1:] for line in status if line.startswith("NSpid:")), []
        )
    assert nspid == [str(os.getpid())], "Cannot verify matching PID namespaces"

    port = get_open_port()
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        _MODEL,
        "--port",
        str(port),
        "--data-parallel-size",
        "2",
        "--data-parallel-backend",
        "ray",
        "--tensor-parallel-size",
        "2",
        "--enable-prefix-caching",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        "32",
    ]
    env = dict(
        os.environ,
        RAY_ADDRESS="local",
        RAY_DP_TEST_TOKEN=uuid.uuid4().hex,
        # Preserve the token in /proc/PID/environ when workers set their titles.
        SPT_NOENV="1",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="1800",
        VLLM_ENGINE_READY_TIMEOUT_S=str(_STARTUP_SECONDS),
        # Ray's default copy prefixes omit TORCH_TPU_. Dense actors need
        # the driver's original DP width and rendezvous after reconfiguration.
        VLLM_RAY_EXTRA_ENV_VARS_TO_COPY=(
            "TORCH_TPU_DP_SIZE,TORCH_TPU_DP_MASTER_ADDR,TORCH_TPU_DP_MASTER_PORT,"
            "TORCH_TPU_SLICEBUILDER_ADDRESSES,TORCH_TPU_TOPOLOGY"
        ),
    )
    env.pop("TPU_MULTIHOST_BACKEND", None)
    log = tmp_path / "ray-dp.log"
    with log.open("w") as output:
        server = subprocess.Popen(
            cmd,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    token = env["RAY_DP_TEST_TOKEN"]
    stopped = False
    try:
        # Leave time for graceful shutdown and emergency cleanup in the 600s lane.
        asyncio.run(asyncio.wait_for(_exercise_server(server, port), timeout=490))
        assert server.poll() is None
        server.send_signal(signal.SIGINT)
        assert server.wait(timeout=45) == 0
        wait_for_tpu_release(timeout=20)
        deadline = time.monotonic() + 5
        while remaining := _server_processes(token):
            if time.monotonic() >= deadline:
                pytest.fail(f"Ray DP processes still running: {remaining}")
            time.sleep(0.1)
        stopped = True
    except BaseException:
        print(log.read_text(errors="replace"), file=sys.stderr)
        raise
    finally:
        if not stopped:
            _force_cleanup(server, token)
