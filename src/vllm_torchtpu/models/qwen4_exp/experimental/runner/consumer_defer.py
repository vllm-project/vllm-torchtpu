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
"""Previous-results wait after the draft launch on a pure KV consumer.

``VLLM_TPU_PD_CONSUMER_DEFER``: ``Qwen38Runner.sample_tokens`` waits for the
previous step's sampled-token copy after this step's draft launch when there is
no KV connector, and before it otherwise, because a connector's save follows
the drafter. A pure KV consumer on a Raiden PD connector saves nothing there:
its ``wait_for_save`` and ``save_kv_layer`` are ``TPURaidenConnector``'s no-ops
and KV leaves an engine only on a producer. With the key set such an engine
defers the wait too; the deferred load submit, the early poll, the save and the
poll keep their places relative to the wait, and only the draft launch moves
ahead of it. Host order only: the same programs with the same inputs.
"""

from __future__ import annotations

from typing import Any


def kv_consumer_defer_refusals(transfer_config: Any, connector: Any) -> list[str]:
    """Why the previous-results wait stays ahead of the draft launch with this
    KV connector (empty: it may follow the launch, as with no connector)."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPURaidenConnector

    why = []
    if (
        transfer_config is None
        or not transfer_config.is_kv_consumer
        or transfer_config.is_kv_producer
    ):
        why.append("only on a KV consumer that is not also a producer")
    if not isinstance(connector, TPURaidenConnector):
        why.append(
            f"only with a Raiden PD consumer connector, not {type(connector).__name__}"
        )
    else:
        cls = type(connector)
        for hook in ("wait_for_save", "save_kv_layer"):
            if getattr(cls, hook) is not getattr(TPURaidenConnector, hook):
                why.append(f"{cls.__name__} has a save path ({hook})")
    return why
