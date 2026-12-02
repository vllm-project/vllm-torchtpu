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
"""TokenCopyHandoff (VLLM_TPU_TOKEN_COPY_HANDOFF): the output thread leaves the
sampled-token copy wait to the runner thread, and still returns when no next
step comes."""

import threading
import time

from vllm_torchtpu.runner.tpu_runner_async_output import TokenCopyHandoff


class _Copy:
    def __init__(self):
        self.completed = False
        self.waited = 0

    def wait(self):
        self.waited += 1
        self.completed = True


def test_idle_runner_falls_back_to_own_wait():
    h = TokenCopyHandoff(idle_grace_s=0.01)
    h.begin_step()
    h.finish_step()
    c = _Copy()
    done = []
    t = threading.Thread(target=lambda: (h.wait(c, h.step), done.append(1)))
    t.start()
    t.join(2)
    assert done and c.waited == 1


def test_later_step_completes_copy_first():
    h = TokenCopyHandoff(idle_grace_s=5.0)
    h.begin_step()
    h.finish_step()
    step = h.step
    c = _Copy()
    h.begin_step()  # the runner starts the next step
    done = []
    t = threading.Thread(target=lambda: (h.wait(c, step), done.append(1)))
    t.start()
    time.sleep(0.05)
    assert not done  # waits on the runner, not the event
    c.completed = True  # the runner's next step lands the copy
    h.copy_done()
    t.join(2)
    assert done and c.waited == 1


def test_flag_default_off():
    from vllm_torchtpu import envs

    assert envs.VLLM_TPU_TOKEN_COPY_HANDOFF is False
    assert envs.VLLM_TPU_CPU_PIN == "off"
