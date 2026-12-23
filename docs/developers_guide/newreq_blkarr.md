# Packed `NewRequestData.block_ids` (`tpu_newreq_blkarr`)

## Motivation

Each `NewRequestData` sent from EngineCore to workers carries one Python `list[int]`
per KV cache group. At high concurrency with long contexts and multi-group hybrid
KV caches, pickling and unpickling thousands of Python `int` objects per admitted
request adds avoidable host CPU overhead, and `BlockTable.append_row` converts
each list element-by-element to int32.

## Design and Invariants

When `--additional-config '{"tpu_newreq_blkarr": true}'` is set:

1. **Live lists on engine side**: `NewRequestData.from_request` wraps
   `data.block_ids` in `PackedBlockIds` (a `tuple` subclass) holding the
   scheduler's live lists without copying.
2. **Single int32 buffer across pickle**: `PackedBlockIds.__reduce_ex__` packs
   the live lists into one contiguous `array.array('i')` buffer plus per-group
   lengths at pickle time. Workers unpickle via `unpack_block_ids` into a tuple
   of `array.array('i')` objects consumed directly by `BlockTable.add_row`,
   `MultiGroupBlockTable.add_row`, `KernelBlockTable.append_row`, and
   `GPUModelRunner._update_states`.
3. **Safe fallbacks**: Empty block tables, non-tuple-of-lists containers, non-int
   values, or values outside int32 range fall back transparently to a plain tuple
   of lists.

## Upstream Tracking

Landed upstream in [vllm-project/vllm#75084](https://github.com/vllm-project/vllm/pull/75084).
This local fallback patch will be removed once the pinned vLLM version includes
`NewRequestData.packed_block_ids`.
