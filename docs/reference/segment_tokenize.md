# Segment-Cached Prompt Tokenization

`SharedFeatures.segment_tokenize` (off by default) makes the API server
tokenize a text prompt piece by piece and keep the token ids of each piece in a
host-RAM cache. A multi-turn chat prompt repeats the earlier turns, so a later
turn encodes only its new pieces. A model directory turns it on from
`shared_features()`; there is no command-line or environment switch. No
performance claim is made yet: a same-rig on/off measurement is pending.

## Why the ids are the same

An HF `tokenizers` pipeline first splits the input at added-token occurrences
(leftmost-longest), then normalizes, pre-tokenizes and encodes each remaining
piece on its own. When that first split depends only on the raw string,

    encode(text) == concat(encode(piece) for piece in split(text))

holds. `segment_tokenize.py` makes the same split, takes pieces it has seen
from the cache, and encodes the new pieces in one `encode_batch` call. Added
tokens map to their ids directly.

## When vLLM's own path is used

The tokenizer is checked once (the answer is kept per tokenizer object). These
tokenizers always use vLLM's tokenization:

- not a transformers `TokenizersBackend` (no HF `tokenizers` backend);
- `split_special_tokens` or `encode_special_tokens` is set;
- no added tokens (nothing to split at);
- an added token with `normalized`, `lstrip`, `rstrip` or `single_word` set;
- a `Metaspace` pre-tokenizer with `prepend_scheme="first"`: it adds the
  prefix only at the start of the full text, so a piece encoded alone can get
  an extra prefix.

These requests also use vLLM's path: `add_special_tokens=True`, a request for
token offsets, and a prompt longer than the tokenizer's truncation length.

## Host RAM

Each tokenizer object has one LRU cache (`vllm.utils.cache.LRUCache`) with a
budget of `CACHE_BYTES` (384 MiB). Each entry is charged the size of its key
string (`sys.getsizeof`, so 1, 2 or 4 bytes per character plus the string
header) plus 8 bytes per token id. Pieces shorter than 64 characters are not
cached. An entry larger than the budget is not cached. The cache goes away
with its tokenizer.

## Threads

The cache lock is held only for lookups and inserts. `encode_batch` runs on a
private copy of the backend without the lock, so with
`--renderer-num-workers` above 1 a cold prompt does not block cache hits on
other renderer threads.
