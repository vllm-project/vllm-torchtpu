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
"""DeepSeek-V4.1 model modules for TPU."""

from .attention import (
    DeepseekV41Attention,
    SWACache,
)
from .cache import (
    ROPE_COMPANION_DIVISOR,
    ROPE_WORDS,
    ROW_BYTES,
    ROW_WORDS,
    WORD_BYTES,
    DsV41CacheMixin,
    PagedCacheRows,
    RawCachePool,
    write_cache,
)
from .ced import (
    DecoderReplayPlan,
    build_decoder_inverse_rows,
    plan_decoder_replay,
    prefix_replay_enabled,
    scatter_decoder_outputs,
    sync_decoder_replay_plan,
)
from .compressor import (
    CompressorStateCache,
    DeepseekCompressor,
    save_compress_norm,
)
from .engram import (
    Engram,
    NgramHashState,
    ParallelEngramEmbedding,
    TpuDPSharedEngramStorage,
    dequant_fp8_rows,
)
from .indexer import (
    DeepseekV41Indexer,
    IndexerCache,
    TpuSparseAttnIndexer,
)
from .metadata import AttentionBackend
from .model import (
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
)
from .moe import DeepseekV41MoE

__all__ = [
    "ROPE_COMPANION_DIVISOR",
    "ROPE_WORDS",
    "ROW_BYTES",
    "ROW_WORDS",
    "WORD_BYTES",
    "AttentionBackend",
    "CompressorStateCache",
    "DecoderReplayPlan",
    "DeepseekCompressor",
    "DeepseekV41Attention",
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Indexer",
    "DeepseekV41MoE",
    "DeepseekV41Model",
    "DsV41CacheMixin",
    "Engram",
    "IndexerCache",
    "NgramHashState",
    "PagedCacheRows",
    "ParallelEngramEmbedding",
    "RawCachePool",
    "SWACache",
    "TpuDPSharedEngramStorage",
    "TpuSparseAttnIndexer",
    "build_decoder_inverse_rows",
    "dequant_fp8_rows",
    "plan_decoder_replay",
    "prefix_replay_enabled",
    "save_compress_norm",
    "scatter_decoder_outputs",
    "sync_decoder_replay_plan",
    "write_cache",
]
