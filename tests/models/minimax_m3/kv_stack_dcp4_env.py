# SPDX-License-Identifier: Apache-2.0
"""The served c48 / c56 attention env (DCP 4, TP 8, int4_per_token_head KV) for the
KV_STACK DCP-4 op tests: every TPU_MINIMAX_M3_* attention / TPU_TIGHT_VMEM / TPU_RAIDEN_* flag of the dash
cdk EXTRA_SERVER_ENV of the c48 and c56 arms (2026-12-26; SP / linear / MoE / norm / DSpark flags are out of
the MSA op chain). c56 is c48 with its deltas (no DCP4 stage, no prefill candidate slots, K27 +f8, ...)."""

C48 = {
    "TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP": "64",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAGE_CACHE": "512",
    "TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAGE_CACHE_TILE_PAGES": "192",
    "TPU_MINIMAX_M3_MSA_PREFILL_BLOCK_Q": "32",
    "TPU_MINIMAX_M3_MSA_PREFILL_WIDTHS": "2/4/6/8/12",
    "TPU_TIGHT_VMEM": "1",
    "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG": "8:64::1024",
    "TPU_MINIMAX_M3_MSA_PAGE_CACHE_SORT": "packed",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAGES_PER_STEP": "16",
    "TPU_MINIMAX_M3_MSA_PREFILL_PRECISION": "qk8",
    "TPU_MINIMAX_M3_DCP_HP_ROUND_FACTOR": "2",
    "TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT": "1",
    "TPU_MINIMAX_M3_MSA_MXU_MASK": "1",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "1",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "1024",
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": "512",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose+lookup+heads",
    "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE": "1",
    "TPU_RAIDEN_FLUSH_REAL_REUSE": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_RAIDEN_STAGED_RESCUE": "1",
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT": "1",
    "TPU_RAIDEN_LRU_REFRESH": "2",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "0.001",
    "TPU_MINIMAX_M3_MSA_PREFILL_K1": "split16+w56",
    "TPU_MINIMAX_M3_INDEXER_DECODE_K21": "cw",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
    "TPU_MINIMAX_M3_DECODE_GLUE_K25": "merge+fold",
    "TPU_MINIMAX_M3_MSA_DECODE_OPT": "pair+rows",
    "TPU_MINIMAX_M3_FP8_SPLIT_BF16": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE_BOUND": "77",
    "TPU_MINIMAX_M3_MSA_PREFILL_K16": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K19": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K23": "srt64+rot",
    "TPU_MINIMAX_M3_K29_GLUE": "unrot2d+rs8+kvhm",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SC": "2",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS": "0",
    "TPU_RAIDEN_STAGING_DMA": "1",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": "1",
    "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES": "65536",
    "TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "96",
    "TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP": "1",
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_MSA_PREFILL_K27": "w512+i4+u32+b1+g1+q3+h1+r1+t1+c2+s2",
    "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": "6",
}

# c56: the keys c48 sets that c56 drops (None) or sets otherwise.
C56_DELTA = {
    "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": None,
    "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES": None,
    "TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": None,
    "TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP": None,
    "TPU_MINIMAX_M3_MSA_PREFILL_K27": "w512+i4+u32+b1+g1+q3+h1+r1+t1+c2+s2+f8",
    "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": None,
    "TPU_RAIDEN_STAGING_CONTIG_ROWS": "1",
}


def served_env(profile: str) -> dict:
    """The env of `profile` ("c48" / "c56"). A caller applies it after removing every key of `all_keys()`
    (a c48 key c56 drops must not leak in from the parent env)."""
    if profile == "c48":
        return dict(C48)
    if profile != "c56":
        raise ValueError(profile)
    env = dict(C48)
    for k, v in C56_DELTA.items():
        if v is None:
            env.pop(k)
        else:
            env[k] = v
    return env


def all_keys() -> set:
    return set(C48) | set(C56_DELTA)
