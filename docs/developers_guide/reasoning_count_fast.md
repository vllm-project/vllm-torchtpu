# Fast Reasoning Token Count (`tpu_reasoning_count_fast`)

## Motivation

When finalizing a response, `ParserEngineReasoningAdapter.count_reasoning_tokens`
re-parses the output via `_counting_parser_engine._single_pass_parse(...)` and
discards the resulting streaming deltas and extracted tool calls. On long
outputs with tool calls or configs where reasoning is unreachable, building
those unused deltas and tool-call objects adds avoidable API-server CPU
overhead.

## Design and Invariants

When `--additional-config '{"tpu_reasoning_count_fast": true}'` is set:

1. **Unreachable reasoning short-circuit**: If no state emitting
   `EventType.REASONING_CHUNK` is reachable from the parser engine config's
   `initial_state` or `ParserState.CONTENT` via `config.transitions`, the count
   is always `0` and decoding/parsing is skipped completely.
2. **Delta-free counting**: Otherwise, the counting engine runs only `_reset()`,
   `_feed(text, token_ids)`, and `_engine.finish()` (respecting
   `_complete_tool_call_validator`) and returns `engine.count_reasoning_tokens(token_ids)`
   without calling `_events_to_delta` or `_build_extracted_result`.
3. **Subclass fallback**: If a `ParserEngine` subclass overrides
   `_single_pass_parse`, the patch logs once and falls back to stock
   `count_reasoning_tokens`.

## Upstream Tracking

Tracked upstream in [vllm-project/vllm#77244](https://github.com/vllm-project/vllm/pull/77244).
This local fallback patch will be removed once the pinned vLLM version includes
delta-free reasoning token counting.
