# SPDX-License-Identifier: Apache-2.0
"""Served decode env profiles for the MKB bench tools (mb.py --env, aot_sweep.py --env).

C48: the c48/c56 served attention env (DCP 4, TP 8, int4_per_token_head KV): every TPU_MINIMAX_M3_* / TPU_DCP* /
TPU_TIGHT_VMEM flag of the served c48 heads arm (cdk argv EXTRA_SERVER_ENV, c48attn/served_env_c48_c56.txt), the
two that file missed (DECODE_GLUE_K25, K29_GLUE); its TPU_DRAFT_* (draft model only) are kept, harmless. The
SP_* / linear / MoE flags are out of the attention chain's scope (SP from 1024 rows, decode T <= 256 is not SP). The c48 served src
was src-76d5ff2eeb (c56: src-0799c21215, this tree's base).
On this tree: INDEXER_CAUSAL_CLAMP on and MSA_PREFILL_K27 without f8 (the tree has no f8 lever), as c48 serves it
now; INDEX_HEADS_FOLDED_SCALES dropped (the tree does not read it).

apply("c48") sets them (overriding) and removes the c16 profile's keys that c48 does not set (cases.SERVED_ENV);
call it before importing any vllm_torchtpu kernel (mb.py / aot_sweep.py do it from --env).
"""

import os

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
    "TPU_DRAFT_DCP_PAIR_MERGE": "1",
    "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "0.001",
    "TPU_MINIMAX_M3_MSA_PREFILL_K1": "split16+w56",
    "TPU_MINIMAX_M3_INDEXER_DECODE_K21": "cw",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
    "TPU_MINIMAX_M3_MSA_DECODE_OPT": "pair+rows",
    "TPU_MINIMAX_M3_FP8_SPLIT_BF16": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE_BOUND": "77",
    "TPU_MINIMAX_M3_MSA_PREFILL_K16": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K19": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K23": "srt64+rot",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SC": "2",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS": "0",
    "TPU_MINIMAX_M3_MSA_PREFILL_K27": "w512+i4+u32+b1+g1+q3+h1+r1+t1+c2+s2",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP": "1",
    "TPU_MINIMAX_M3_DECODE_GLUE_K25": "merge+fold",
    "TPU_MINIMAX_M3_K29_GLUE": "unrot2d+rs8+kvhm",
}

# Served model constants (MiniMax-M3.1 at TP 8, DCP 4): max model len 1M -> 2048 logical DCP blocks per request,
# MSA_MAX_FREE bound (score_bound of the loaded norms, logged by the server) 76.7 <= MAX_FREE_BOUND 77.
C48_PAGES_PER_SEQ = 1048576 // (4 * 128)
C48_SCORE_BOUND = 76.7

PROFILES = {"c48": C48}
ENV_KEY = "MKB_SERVED_ENV"


def apply(profile: str) -> None:
    if not profile or profile == "c16":
        return
    env = PROFILES[profile]
    os.environ[ENV_KEY] = profile  # cases.py skips its c16 defaults when imported from now on
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases

    for k, v in cases.SERVED_ENV.items():
        if k not in env and os.environ.get(k) == v:
            del os.environ[k]
    os.environ.update(env)


def configure_max_free(profile: str) -> None:
    """msa_attention_lse.configure_max_free as the served model calls it (model.py _configure_max_free)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

    if profile == "c48":
        msa_attention_lse.configure_max_free(C48_SCORE_BOUND, bf16_query_bound=C48_SCORE_BOUND)
    else:
        msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
