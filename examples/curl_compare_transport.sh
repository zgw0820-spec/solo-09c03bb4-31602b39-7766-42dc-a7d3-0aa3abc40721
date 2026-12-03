#!/usr/bin/env bash
# Compare transport volume for the same long work-order request via /complete:
#   1) new compact kvcompact-1 wire   (examples/requests/compare_compact.json)
#   2) original base64 NDJSON forced  (examples/requests/compare_ndjson.json)
#
# Each /complete response reports the ACTUAL prefill format and the number of
# raw prefill response-body bytes the decode end read (half batches included).
# The script prints both and fails if the compact body is not smaller.
#
# Usage: examples/curl_compare_transport.sh [BASE_URL]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${1:-${BASE_URL:-http://127.0.0.1:8000}}"
TMP_COMPACT="$(mktemp /tmp/wo_compact.XXXXXX.json)"
TMP_NDJSON="$(mktemp /tmp/wo_ndjson.XXXXXX.json)"
trap 'rm -f "$TMP_COMPACT" "$TMP_NDJSON"' EXIT

echo "== POST ${BASE}/complete with prefill_format=compact =="
curl -sS --fail-with-body -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/compare_compact.json" -o "$TMP_COMPACT"

echo "== POST ${BASE}/complete with prefill_format=ndjson (original) =="
curl -sS --fail-with-body -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/compare_ndjson.json" -o "$TMP_NDJSON"

python3 - "$TMP_COMPACT" "$TMP_NDJSON" <<'PY'
import json, sys

compact = json.load(open(sys.argv[1], encoding="utf-8"))
ndjson = json.load(open(sys.argv[2], encoding="utf-8"))

cb = compact["prefill_bytes_read"]
nb = ndjson["prefill_bytes_read"]
print("\n================ transport comparison (same 163-token request) ================")
print(f"compact kvcompact-1 : format={compact['prefill_format']:<8} "
      f"bytes_read={cb:>8d} status={compact['status']}")
print(f"original NDJSON    : format={ndjson['prefill_format']:<8} "
      f"bytes_read={nb:>8d} status={ndjson['status']}")
if cb < nb:
    print(f"compact smaller by {nb - cb} bytes ({(1 - cb / nb) * 100:.1f}% reduction)")
else:
    print(f"FAIL: compact {cb} >= ndjson {nb}")
    sys.exit(1)
if compact["continuation_token_ids"] != ndjson["continuation_token_ids"]:
    print("FAIL: continuations differ between formats")
    sys.exit(1)
print("continuations identical across formats: OK")
print("compact continuation:", compact["continuation_text"])
PY
