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
"""Save a NixlConnector host-buffer prefill once, after its last chunk.

In vLLM v0.34.0, ``NixlBaseConnectorScheduler._build_save_meta`` (in
``vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py``) saves the
blocks allocated in each step and skips a request in a step that allocates none.
A prefill chunk that ends mid-block saves that block half filled. The step that
fills the rest does not list the block as new, and when that step completes the
prefill without allocating a block, the request is never saved again. The decode
instance then reads stale KV. Host-buffer mode is the only NixlConnector mode on
TPU, so concurrent chunked prefill hits this.

The replacement keeps each request's block table and saves all of it on the step
that completes the prefill. It patches the method rather than subclassing because
NixlConnector builds its pull or push scheduler itself. A subclass would have to
replace both schedulers and the connectors that build them, under a connector name
that differs from the one GPU peers use.
"""

from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data

from vllm_torchtpu.core.newreq_blkarr import source_sha256
from vllm_torchtpu.distributed.kv_transfer.connector_names import kv_connector_names
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# vLLM v0.34.0's NixlBaseConnectorScheduler._build_save_meta.
BUILD_SAVE_META_SHA256 = (
    "251dcb82e8e08d6421c3c4382d996623dc24baed9ba7a865f7daefd6d8d1e25c"
)
_PATCH_FLAG = "_vllm_torchtpu_save_on_completion"


def _build_save_meta(self: Any, meta: Any, scheduler_output: Any) -> None:
    tables: dict[str, list[list[int]]] = self.__dict__.setdefault(
        "_tpu_save_block_ids", {}
    )
    # Requests aborted before their prefill completed.
    for req_id in tables.keys() - self._reqs_need_save.keys():
        del tables[req_id]
    assert scheduler_output.num_scheduled_tokens is not None
    for req_id, block_id_groups, is_full_table in yield_req_data(scheduler_output):
        req = self._reqs_need_save.get(req_id)
        if req is None:
            continue
        if block_id_groups is not None:
            if is_full_table or req_id not in tables:
                tables[req_id] = [list(blocks) for blocks in block_id_groups]
            else:
                for blocks, new in zip(tables[req_id], block_id_groups, strict=True):
                    blocks.extend(new)
        num_scheduled = scheduler_output.num_scheduled_tokens[req_id]
        if req.num_computed_tokens + num_scheduled < req.num_prompt_tokens:
            continue
        assert req.kv_transfer_params is not None
        meta.add_new_req_to_save(
            request_id=req_id,
            # The whole table, so the SSM clip applies. Upstream turns it off
            # (clip_ssm=False) only for its per-step lists.
            local_block_ids=self.get_exchange_clipped_blocks(tuple(tables.pop(req_id))),
            kv_transfer_params=req.kv_transfer_params,
        )
        self._reqs_need_save.pop(req_id)


def patch_nixl_host_buffer_save(vllm_config: "VllmConfig | None" = None) -> None:
    """Replace ``_build_save_meta`` when NixlConnector is a KV connector in effect."""
    # Workers enter their stages without a config, and only the engine core's
    # scheduler builds save metadata.
    if vllm_config is None:
        return
    kv_transfer_config = vllm_config.kv_transfer_config
    # Also as a multi-connector's child, so the patch never depends on the
    # platform rejecting that setup.
    if kv_transfer_config is None or "NixlConnector" not in kv_connector_names(
        kv_transfer_config
    ):
        return
    # Imported only here: importing the nixl package loads the native NIXL agent.
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )

    current = NixlBaseConnectorScheduler._build_save_meta
    if getattr(current, _PATCH_FLAG, False):
        return
    sha = source_sha256(current)
    if sha != BUILD_SAVE_META_SHA256:
        raise RuntimeError(
            "NixlConnector on TPU patches NixlBaseConnectorScheduler._build_save_meta, "
            f"but its source ({sha[:12]}, want {BUILD_SAVE_META_SHA256[:12]}) is not "
            "the one the patch targets. If the pinned vLLM now saves every block of a "
            "chunked prefill, remove the patch; otherwise update it."
        )
    setattr(_build_save_meta, _PATCH_FLAG, True)
    NixlBaseConnectorScheduler._build_save_meta = _build_save_meta
    logger.info(
        "Applied TPU patch: NixlConnector host-buffer prefills save every block once, "
        "after their last chunk."
    )
