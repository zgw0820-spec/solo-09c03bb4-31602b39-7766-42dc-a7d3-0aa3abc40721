#!/usr/bin/env bash
# Last-batch / end-frame loss example: the prefill emits ALL KV batches (the
# final compact batch carries the single prompt-last logits copy) and then
# closes without the terminal done frame (prefill_options.drop_done_after_last).
# The decode end must adopt every complete batch and continue directly with
# reused_prompt_tokens == prompt_tokens and recomputed_prompt_tokens == 0,
# matching single-process greedy generation.
#
# Usage: examples/curl_last_batch_lost.sh [BASE_URL]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${1:-${BASE_URL:-http://127.0.0.1:8000}}"

echo "== POST ${BASE}/complete  (all batches, terminal end frame lost) =="
curl -sS --fail-with-body \
  -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/disconnect_last_batch.json" \
  | python3 -m json.tool
