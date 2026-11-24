# draft_vocab_rank.u32.gz

Frequency ranking of the Qwen3.8 vocabulary for `VLLM_TPU_DRAFT_VOCAB_K`
(`models/vllm/qwen4_exp/draft_vocab.py`): gzip of little-endian uint32 target token ids,
most frequent first, the top 131072 ids (the draft keeps the first K below the vocab size).

Built from benchmark-independent public text only: no agentx, GSM8K or other eval
outputs. Corpora are offline copies in `gs://cloud-devkit/datasets/`, tokenized with
the Qwen3.8-Flash-Next tokenizer (`gs://cloud-devkit/ckpt/hf/Qwen/Qwen3.8-Flash-Next-FP8/tokenizer.json`).

| corpus | path | tokens |
|---|---|---|
| source-code dump (huggingface-transformers et al.) | `compass/target_codebase.txt` | 19.6M |
| English literature | `compass/target_literature_english.txt` | 0.9M |
| speed_bench_mix prompts (code completion, RAG, chat) | `speed_bench_mix/requests.jsonl` | 11.0M |
| spec_bench_custom (math, QA, RAG, summarization, translation) | `spec_bench_custom/*.jsonl` | 0.1M |
| MMLU-Pro questions, options and CoT | `hf_cache/TIGER-Lab/MMLU-Pro` | 2.1M |
| LongBench-v2 contexts (first 150M chars) | `hf_cache/zai-org/LongBench-v2` | 40.4M |
| total | | 74.1M (143968 distinct ids) |

Order: the 33 added/special tokens of `tokenizer.json` first, then by count (descending),
ties and unseen ids by id. Commands (tools/qwen38_draft_vocab/):

    python build_map.py tokenizer.json <corpus dir> <out dir>   # counts.npy, stats.json
    python make_rank.py tokenizer.json draft_vocab_rank.u32.gz 131072

sha256 7304a33fda14c87828c21cdc7c64b6b8ca835b0d7193503d33c493a389bcacf6.
