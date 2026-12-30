#!/usr/bin/env bash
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
#
# Minimal serving smoke test for the `--target prod` Docker image.
# Verifies that `vllm serve` boots on TPU and answers /health, /v1/models,
# /v1/completions, and /v1/chat/completions (including xgrammar json_schema
# structured output) inside the minimal runtime image without build toolchains,
# git, or test-only packages.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
PORT="${PORT:-8000}"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-900}"

# Confirm the pod is running the minimal prod image (tcmalloc + procps present;
# OS build/dev tools absent) so a misconfigured step cannot pass vacuously on dev.
# PyPI `ninja` (/usr/local/bin/ninja) is a runtime dependency of vLLM
# (requirements/common.txt) and is expected in prod; assert Debian's
# `ninja-build` package is absent instead.
if [[ -z "${LD_PRELOAD:-}" || ! -e "${LD_PRELOAD}" ]]; then
  echo "PROD_SERVE_SMOKE_FAIL: LD_PRELOAD is unset or missing (${LD_PRELOAD:-<unset>})" >&2
  exit 1
fi
if ! command -v ps >/dev/null 2>&1; then
  echo "PROD_SERVE_SMOKE_FAIL: expected procps (ps) in prod image" >&2
  exit 1
fi
for tool in gcc g++ cmake git; do
  if command -v "${tool}" >/dev/null 2>&1; then
    echo "PROD_SERVE_SMOKE_FAIL: unexpected build tool '${tool}' in prod image" >&2
    exit 1
  fi
done
if ! command -v dpkg-query >/dev/null 2>&1; then
  echo "PROD_SERVE_SMOKE_FAIL: expected dpkg-query in prod image" >&2
  exit 1
fi
if [[ "$(dpkg-query -W -f='${Status}' ninja-build 2>/dev/null || true)" == *"install ok installed"* ]]; then
  echo "PROD_SERVE_SMOKE_FAIL: unexpected Debian package 'ninja-build' in prod image" >&2
  exit 1
fi

vllm serve "${MODEL}" \
  --tensor-parallel-size 1 \
  --max-model-len 1024 \
  --max-num-batched-tokens 256 \
  --max-num-seqs 8 \
  --compilation-config '{"compile_sizes":[16,256]}' \
  --host 127.0.0.1 \
  --port "${PORT}" &
SERVER_PID=$!

cleanup() {
  kill -TERM "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

deadline=$((SECONDS + STARTUP_TIMEOUT_S))
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "PROD_SERVE_SMOKE_FAIL: server exited during startup" >&2
    exit 1
  fi
  if [[ "${SECONDS}" -ge "${deadline}" ]]; then
    echo "PROD_SERVE_SMOKE_FAIL: server did not become healthy within ${STARTUP_TIMEOUT_S}s" >&2
    exit 1
  fi
  sleep 5
done

# Use only Python stdlib so the smoke works inside prod without test extras.
python3 - "${PORT}" "${MODEL}" <<'PY'
import json
import sys
import urllib.request

port, model = sys.argv[1], sys.argv[2]
base_url = f"http://127.0.0.1:{port}"


def call_json(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if payload is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{path} returned HTTP {resp.status}")
        return json.load(resp)


models = call_json("/v1/models")
model_ids = [m["id"] for m in models.get("data", [])]
assert model in model_ids, f"Expected {model!r} in /v1/models: {model_ids!r}"
print(f"PASS /v1/models: {model_ids}")

comp = call_json(
    "/v1/completions",
    {
        "model": model,
        "prompt": "The capital of France is",
        "max_tokens": 16,
        "temperature": 0,
    },
)
comp_text = comp["choices"][0]["text"]
assert "paris" in comp_text.lower(), f"Unexpected completion: {comp_text!r}"
print(f"PASS /v1/completions: {comp_text!r}")

chat = call_json(
    "/v1/chat/completions",
    {
        "model": model,
        "messages": [
            {"role": "user", "content": "Return JSON with city set to Paris."}
        ],
        "max_tokens": 32,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "city_response",
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        },
    },
)
content = chat["choices"][0]["message"]["content"]
parsed = json.loads(content)
assert (
    isinstance(parsed, dict)
    and isinstance(parsed.get("city"), str)
    and parsed["city"].strip()
), f"Unexpected structured output: {content!r}"
print(f"PASS /v1/chat/completions (json_schema): {parsed!r}")
PY

echo "PROD_SERVE_SMOKE_OK"
