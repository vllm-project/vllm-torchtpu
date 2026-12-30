# Packed FP8 Index Selection

`selection.py:select_topk_indices` is the top-level dense scoring and top-k
entry point for the DeepSeek-V4.1 packed FP8 indexer. It coordinates
`fp8/dense_logits_v2.py` (TPU v7 paged MQA scoring), `fused_score_topk.py`
(persistent TensorCore + SparseCore MPMD scoring, block top-k, and candidate
publication over a bounded 512 MiB HBM ring), `streaming_topk.py` (unordered
SparseCore DeepSelect-style top-k with optional fused `logical_blocks`
remapping), and `pipeline.py` (tiled score/select overlapping).

For sparse candidate-reusing layers, `fp8/candidates.py` deduplicates and
gathers each query pair's union of published candidate blocks on SparseCore
into compact 128-token packed FP8 pages, and `fp8/sparse_logits.py` scores
those unions into contiguous per-query score windows. `publication.py` holds
the shared FP32 radix key ordering (`_ordered_bits`, `ORDERED_NEG_INF`) and
SparseCore candidate-block scoring/radix helpers.

## Packed FP8 Record Layout (132 B/token)

| Stack | Record size | Payload layout | Scales |
| --- | --- | --- | --- |
| Legacy `indexer/` | 256 B | 2 BF16 D128 keys per 128-word row, unpacked to BF16 before scoring | None (unquantized BF16) |
| `index_selection/fp8/cache.py` | 132 B | Feature-major `[33, page_size]` pages in 1 or 2 `int32[*, 128]` banks: words `[0..31]` pack D128 FP8 E4M3FN (`byte d % 4` of word `[d // 4, t]` holds `K[t, d]`) | Field 32 holds 1 power-of-two FP32 scale per key (`2^ceil(log2(max(absmax, 1e-4) / 448))`) |

Each `[33, page_size]` page is rounded to whole 128-word owner rows
(`page_rows = ceil(33 * page_size / 128)`; 33 rows for `page_size=128`, 66 rows
for `page_size=256`). Unwritten keys are masked by sequence lengths.
`write_fp8_records` routes verified TPU v7 decode buckets through
`fp8/prepare.py:prepare_sorted_fp8` and falls back to
`_write_fp8_records_native` otherwise; `read_fp8_records` decodes selected
records to BF16 via `fp8_wire.dequantize_to_bf16`.

## `select_topk_indices` Routing Table

| Condition | Path | Notes |
| --- | --- | --- |
| `tokens == 0` | Empty return | Returns `(0, min(topk, score_width))` (plus `(0, blocks.count)` if `blocks` is set). |
| `blocks is None`, `narrow_prefill=True`, `unordered=True`, TPU, `tokens >= 512`, `min(batch_max.max(), score_width) <= topk` | Short-context fast path (`short_result`) | Emits `0..length-1` (`-1` pad) without launching scoring or top-k kernels. |
| `blocks is None`, `narrow_prefill=True`, `unordered=True`, TPU, `can_tile_prefill`, no trailing padding, `lengths.max() <= tile_width` | Narrowed prefill tile | Calls `select_width(tile_width, chunk)` so single-tile contexts score only one K tile. |
| `stream_select` (`unordered=True`, `topk <= width`, `streaming_topk.is_supported(capacity, topk, ...)`) and `fused_score_topk.is_supported(...)` | Persistent TC+SC `fused_score_topk` | Co-schedules TC scoring and SC block top-k/publication over a bounded `<= 512 MiB` combined `scores_ring` + `maxima_ring` HBM ring. Skips `finalize` when `can_skip_short_rows` is true. |
| `stream_select` true, outside `fused_score_topk` envelope, `use_pipeline` true (`chunk_rows <= rows`, `tokens % chunk_rows == 0`, aligned or `blocks` set) | Pipelined `dense_logits_v2` + `streaming_topk` (+ `blocks.publish`) | Unwraps `fp8_paged_mqa_logits` inside `pipeline_score_topk` with shared `_scheduling_group_id` tags, optional longest-wave-first `tile_order` for 2-3 decode tiles, and `finalize`. |
| `stream_select` true, outside `fused_score_topk` envelope, `use_pipeline` false (e.g., `chunk_rows > rows`, `tokens % chunk_rows != 0`, or `blocks is None` with serial padding and `chunk_rows % query_tile != 0`) | Serial `dense_logits_v2` + `streaming_topk` (+ `blocks.publish`) | Runs `pipeline_score_topk(..., bounded=False, serial=True)` over padded score tiles, slices outputs back to `[:tokens]`, and does not call `finalize`. |
| `not stream_select` (`unordered=False`, `topk > width`, or `streaming_topk` unsupported) | Serial `dense_logits_v2` + `from_scores` | Runs `pipeline_score_topk(..., bounded=False, serial=True)` over padded score tiles, slices outputs back to `[:tokens]`, and does not call `finalize`. |

## Callback Contracts

- `from_scores(scores, row_lengths, *, start) -> tuple[jax.Array, jax.Array | None]`
  - Called only on the serial fallback path (`not stream_select`).
  - `scores`: `float32[tile_rows, width]` from `fp8_paged_mqa_logits(..., visible_only=True)`. Only columns in `[0, row_lengths[i])` are written (invalid page holes inside that prefix are `-inf`); tail writes at or beyond `row_lengths[i]` are skipped and are **not** guaranteed to be `-inf`. `from_scores` must ignore all columns `>= row_lengths[i]`.
  - `row_lengths`: `int32[tile_rows]` clipped to `[0, width]` with invalid-request rows set to `0`.
  - `start`: starting query row index of the tile in the padded batch.
  - Returns `(indices, published)` where `indices` has shape `[tile_rows, min(topk, width)]` (`int32`, `-1` for padding) and `published` has shape `[tile_rows, blocks.count]` (`int32`, `-1` for padding) when `blocks is not None`, or `None` otherwise. `select_topk_indices` does not run `finalize` on this path, so `from_scores` owns short-row and invalid-row handling.

- `blocks: TileBlocks(count, block_size, publish)` and `blocks.publish(scores, row_lengths, count, block_size, unordered, *, scheduling_group_id=None) -> jax.Array`
  - Called on both the pipelined and serial `streaming_topk` fallback paths (whenever `stream_select` is true outside `fused_score_topk`); the fused TC+SC path publishes candidate blocks inside SparseCore without invoking `blocks.publish`.
  - `scores`: `float32[tile_rows, capacity]` from `fp8_paged_mqa_logits(..., visible_only=True)`. Tail writes past `row_lengths[i]` are skipped and are **not** guaranteed to be `-inf`; `blocks.publish` must ignore all columns `>= row_lengths[i]` (invalid page holes within `[0, row_lengths[i])` are `-inf`).
  - `row_lengths`: `int32[tile_rows]` clipped to `[0, width]`, `0` for invalid requests.
  - `count`, `block_size`, `unordered`: `blocks.count`, `blocks.block_size`, and the caller's `unordered` flag.
  - `scheduling_group_id`: optional group ID shared with the tile's `streaming_topk` call and the next tile's score call so XLA overlaps TC and SC.
  - Returns `int32[tile_rows, count]` of logical block IDs (`-1` padding). On the pipelined path, `select_topk_indices` masks invalid-request rows to `-1` in `finalize`; on the serial `stream_select` path, `finalize` is skipped, so `blocks.publish` must emit `-1` for zero-length/invalid rows.

## Coexistence & Legacy `indexer/` Removal

Tracked in RFC #4825. This package lives under
`models/deepseek_v41/experimental/kernels/index_selection/` and coexists
temporarily beside the legacy single-bank BF16
`kernels/experimental/deepseek_v41/indexer/` kernels (#2751, #3537) while the
packed FP8 indexer stack lands (#4468 kernels, #4470 TorchTPU adapter). Once
the model integration switch-over PR (#1459) replaces all `indexer/` callers
with `index_selection/` and its adapter and TPU v7x verification confirms
performance targets, green CPU/TPU CI, and end-to-end accuracy
(BabyVision / DeepSWE-Bench), `kernels/experimental/deepseek_v41/indexer/`
will be removed in a dedicated follow-up cleanup PR.
