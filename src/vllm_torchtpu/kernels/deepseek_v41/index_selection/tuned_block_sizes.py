# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

# (TPU generation, score width, candidate count, records per candidate block).
PUBLISH_CANDIDATE_SHAPES = frozenset({(7, 16384, 2048, 8)})
# (generation, queries, token-score width, block size): (rows, output blocks).
PUBLISH_BLOCK_MAX_CONFIG = {(7, 96, 98816, 8): (96, 1024)}


@dataclass(frozen=True)
class StreamingTopKConfig:
    loop_unroll: int = 1
    bootstrap_multiplier: int = 4
    bitonic_ids: bool = False


# (generation, score width, topk): measured scan, bootstrap and output sorting.
STREAMING_TOPK_CONFIG = {
    (7, width, 512): StreamingTopKConfig(4, 8, True)
    for width in (16384, 32768, 49408, 98816, 262144, 524288, 1048576)
}

# (generation, rows, score width, topk): subcores per row. 16-row decode buckets
# of the full-width indexer rows, where few live rows would leave most subcores
# idle; at 32 rows (18 live) the split was slower in the step.
# Chosen for long contexts: rows under ~40k tokens and idle ranks pay ~1-3 us.
# Measured with the default 8192-score blocks on unmapped rows.
STREAMING_TOPK_ROW_SPLIT = {(7, 16, 1048576, 512): 4}
