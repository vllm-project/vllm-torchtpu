# Stage-3 grouped KV transfer

A connector defines which cache groups move. Its worker maps those groups to
transfer tags. Use the same group order on the producer and consumer. The first
group supplies the primary block IDs. A single request-state group also needs
a worker that supports grouped pages.

| Owner | Hook | Contract |
| --- | --- | --- |
| Connector | `_build_stage3_transfer_groups(config)` | Return a nonempty tuple of `_Stage3TransferGroup` in transfer order. Each `cache_group_index` indexes the scheduler's cache groups, not this tuple. The default selects attention groups. |
| Connector | `_raiden_worker_type()` | Return the worker class for this layout. Defaults to `TPURaidenConnectorWorker`. |
| Worker | `_uses_stage3_grouped_pages()` | Static capability check used by both roles. The default enables grouped pages for DSv4 admission. |
| Worker | `_stage3_grouped_spans(meta, num_tokens)` | Return source page ID tuples in group order and pool span registrations for this rank. An empty span list means the rank owns no bytes. |
| Worker | `_stage3_grouped_destination_pages(meta, num_tokens)` | Return transfer tags, flattened destination page IDs and page counts per tag, in matching order. |
| Connector | `supports_stage3_grouped_prefix_loads` | Defaults to false. Opt in only when the worker handles suffix loads and destination clipping. Requires `TPU_RAIDEN_PREFIX_AWARE_LOAD=1` and a reshard client with `dst_skip_bytes` support. |
| Worker | `_stage3_dst_skip_bytes(meta, skip_tokens, num_tags, fa_tag_count)` | Return one byte offset per tag. The default clips the first `fa_tag_count` tags identically and leaves trailing Mamba state tags at zero; on grouped-page layouts where state groups live in `_stage3_transfer_groups`, `fa_tag_count == num_tags`, so workers with state tags or non-uniform token byte rates must override this hook. |

## Page selection and failures

Token groups transfer the pages covering the committed prefix, excluding any
trailing lookahead. Request state requires PCP and DCP of one and no windowed
groups. For a nonempty prefix, transfer only the committed state page. With
`K` speculative checkpoints it sits `K + 1` entries from the end. A positional
table has `ceil(num_tokens / page_tokens) + K` entries. Other state tables have
`1 + K` entries.

A local prefix must end on a page boundary in every token group (DCP=1). Keep
full token tables in `group_block_ids` for absolute positions, but report only
the primary suffix in `local_block_ids` on failure. State pages always move
whole.

A rank with no spans still waits for scheduler finish before reporting an ahead
send as complete. If the final pages differ, retire the old UUID and its pending
outcome before registering the replacement.
