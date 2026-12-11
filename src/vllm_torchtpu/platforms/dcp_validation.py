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
"""Static admission of decode context parallelism (DCP) on TPU.

Mirrors pcp_validation.py for the decode axis. vLLM checks the DCP size
against TP and PCP (vllm/config/parallel.py) and, for models without MLA,
against the KV head count (vllm/config/model.py). Two more contracts hold
for DCP on TPU, and a violation of either is a wrong answer rather than an
error:

1. A DCP group must hold one KV head. vLLM orders the ranks TP-major with PCP
   innermost inside a DCP group, gives TP rank r the KV head
   r // (tp / num_kv_heads), and every PCP rank of a TP rank holds that rank's
   heads, so a group holds one head only if dcp divides
   (tp / num_kv_heads) * pcp. Qwen3.5-397B (2 KV heads): TP8 admits DCP 1, 2,
   4; TP16 up to 8; TP32 up to 16. TP8 with DCP8 would attend head-1 queries
   against head-0 pages on ranks 0..3. An MLA cache is one latent that every
   rank holds, so every DCP size vLLM admits holds one head, including the
   PCP manager's DCP = TP x PCP (GLM-5.2 at TP2, PCP4, DCP8).
   The one exception is an architecture registered with
   ``register_kv_head_spanning_dcp_architectures`` (``distributed/dcp.py``).
   It runs its own attention kernel and KV cache spec, which hold several KV
   heads per rank, so where its DCP group is wider than a KV head's TP
   replicas (``dcp_group_spans_kv_heads``) this rule is left to that module:
   its patch of vLLM's GQA check makes such a group hold whole KV heads, and
   a stock attention layer refuses to run one. A registered architecture's
   narrower groups run the stock kernels and keep this rule.
2. The Raiden connector names a decode engine's layout without the DCP axis
   when the engine runs attention-DP. ``validate_raiden_pd_config`` (in
   ``distributed/kv_transfer/raiden_pd_validation.py``) refuses that layout
   with the connector's other startup rules, so this module does not check it.

pcp_validation.py and the PCP manager own the other PCP x DCP rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vllm_torchtpu.distributed.dcp import dcp_group_spans_kv_heads
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class DcpStaticConfig:
    dcp_size: int
    tp_size: int
    pcp_size: int
    total_num_kv_heads: int
    use_mla: bool

    @property
    def enabled(self) -> bool:
        return self.dcp_size > 1

    @property
    def num_kv_heads(self) -> int:
        """The distinct KV heads the ranks hold: one MLA latent, else the
        model's KV heads (0 when unknown)."""
        return 1 if self.use_mla else self.total_num_kv_heads


# TODO(https://github.com/vllm-project/vllm/pull/73500): remove this function
# and the head rule that calls it once the vLLM pin includes that change. It
# makes vLLM's GQA check refuse a DCP size that does not divide
# tp_size // num_kv_heads, the one condition this rule adds to that check.
def admissible_dcp_sizes(
    tp_size: int, total_num_kv_heads: int, pcp_size: int = 1
) -> tuple[int, ...]:
    """DCP sizes whose groups hold one KV head over TP x PCP, ascending.

    A group spans the PCP ranks of consecutive TP ranks, so it holds one head
    when it stays inside the (tp / heads) * pcp ranks of one head. When every
    TP rank holds distinct heads (tp < heads), only the PCP ranks of one TP
    rank share them.
    """
    if tp_size <= 0 or total_num_kv_heads <= 0 or pcp_size <= 0:
        return (1,)
    if tp_size < total_num_kv_heads or tp_size % total_num_kv_heads:
        ranks_per_head = pcp_size
    else:
        ranks_per_head = tp_size // total_num_kv_heads * pcp_size
    return tuple(d for d in range(1, ranks_per_head + 1) if ranks_per_head % d == 0)


class DcpStaticSupportValidator:
    @staticmethod
    def from_vllm_config(vllm_config: Any) -> DcpStaticConfig:
        parallel_config = vllm_config.parallel_config
        # A config built without a model (test fixtures, dry runs) has no KV
        # head count; 0 keeps only the vLLM divisibility rule.
        model_config = vllm_config.model_config
        total_num_kv_heads = (
            0 if model_config is None else int(model_config.get_total_num_kv_heads())
        )
        return DcpStaticConfig(
            dcp_size=int(parallel_config.decode_context_parallel_size),
            tp_size=int(parallel_config.tensor_parallel_size),
            pcp_size=int(parallel_config.prefill_context_parallel_size),
            total_num_kv_heads=total_num_kv_heads,
            use_mla=model_config is not None and bool(model_config.use_mla),
        )

    @staticmethod
    def validate_platform_config(vllm_config: Any) -> DcpStaticConfig:
        config = DcpStaticSupportValidator.from_vllm_config(vllm_config)
        if not config.enabled:
            return config
        if (config.tp_size * config.pcp_size) % config.dcp_size:
            raise ValueError(
                f"tp_size={config.tp_size} x pcp_size={config.pcp_size} must be "
                f"divisible by dcp_size={config.dcp_size}."
            )
        if config.num_kv_heads > 0:
            admissible = admissible_dcp_sizes(
                config.tp_size, config.num_kv_heads, config.pcp_size
            )
            # A registered architecture's own kernel serves a DCP group wider
            # than a KV head's TP replicas; distributed/dcp.py checks it.
            if config.dcp_size not in admissible and not dcp_group_spans_kv_heads(
                vllm_config
            ):
                raise ValueError(
                    "A DCP group must share one KV head: with "
                    f"{config.num_kv_heads} KV heads over TP {config.tp_size} x "
                    f"PCP {config.pcp_size}, a DCP group of {config.dcp_size} "
                    "ranks (PCP ranks innermost, then consecutive TP ranks) holds "
                    "more than one head, so --decode-context-parallel-size must "
                    f"be one of {list(admissible)}. An architecture registered "
                    "with register_kv_head_spanning_dcp_architectures (in "
                    "vllm_torchtpu.distributed.dcp) is exempt where its DCP "
                    "group is wider than a KV head's TP replicas: its own "
                    "attention kernel serves such a group."
                )
        logger.info(
            "DCP admitted: dcp=%d tp=%d pcp=%d kv_heads=%d%s.",
            config.dcp_size,
            config.tp_size,
            config.pcp_size,
            config.num_kv_heads,
            " (MLA latent)" if config.use_mla else "",
        )
        return config
