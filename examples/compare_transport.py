"""Compare compact vs original NDJSON prefill transport through ``/complete``.

For the *same* long work-order request it issues two independent completions
(one per format selector -- each completion opens exactly one prefill stream):

    .venv/bin/python examples/compare_transport.py
    BASE_URL=http://127.0.0.1:8000 .venv/bin/python examples/compare_transport.py

For every call it prints the ACTUAL negotiated ``prefill_format`` and the raw
pre-fill response-body byte counter ``prefill_bytes_read`` (half batches
included), then checks:

1. the compact response body read by the decode end is strictly smaller than
   the original NDJSON body for the identical request;
2. both continuations equal the single-process greedy reference and each other.

Exits non-zero if any call fails, the size requirement is violated or the
continuations diverge.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import weights_path  # noqa: E402
from app.model import CausalLM, greedy_generate  # noqa: E402

REQUEST_DIR = ROOT / "examples" / "requests"


def _load(name: str) -> dict:
    return json.loads((REQUEST_DIR / name).read_text(encoding="utf-8"))


def _post(client: httpx.Client, payload: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    resp = client.post("/complete", json=payload)
    wall = (time.perf_counter() - t0) * 1000
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    return resp.json(), wall


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    base = base.rstrip("/")
    model = CausalLM.load(weights_path())

    compact_req = _load("compare_compact.json")
    ndjson_req = _load("compare_ndjson.json")
    # Same tokens/steps/grid in both files; guard against drift.
    assert compact_req["tokens"] == ndjson_req["tokens"]
    tokens = compact_req["tokens"]
    steps = compact_req["max_new_tokens"]
    bs = compact_req["batch_size"]

    print(f"# Transport comparison  base={base}")
    print(f"# prompt_tokens={len(tokens)} max_new_tokens={steps} batch_size={bs}")
    print(f"# model sha256={model.weights_sha256()[:16]}")

    failures = 0
    with httpx.Client(base_url=base, timeout=httpx.Timeout(60.0)) as client:
        try:
            health = client.get("/healthz").json()
            print(f"# decode version={health.get('version')} "
                  f"prefill_formats={health.get('prefill_formats')} "
                  f"prefill_url={health.get('prefill_base_url')}")
        except Exception as exc:  # noqa: BLE001
            print(f"!! cannot reach decode service at {base}: {type(exc).__name__}: {exc}")
            print("   start it with: docker compose up --build  or  bash scripts/run_local_stack.sh")
            return 2

        # 0) Default selector (auto) on the plain normal request: after both
        # ends are updated the actual format must be compact.
        normal = _load("normal.json")
        try:
            d_auto, wall_auto = _post(client, normal)
            print(f"\n[default/auto] actual={d_auto['prefill_format']} "
                  f"bytes={d_auto['prefill_bytes_read']} status={d_auto['status']} "
                  f"wall={wall_auto:.0f}ms")
            if d_auto["prefill_format"] != "compact":
                print("  NOTE: default did not negotiate compact "
                      "(a prefill end may be old; NDJSON fallback is expected)")
        except Exception as exc:  # noqa: BLE001
            print(f"[default/auto] failed: {exc}")
            failures += 1

        rows = []
        for label, req in (("compact", compact_req), ("ndjson", ndjson_req)):
            try:
                data, wall = _post(client, req)
            except Exception as exc:  # noqa: BLE001
                print(f"[{label}] request failed: {exc}")
                failures += 1
                continue
            rows.append((label, data, wall))
            print("\n" + "=" * 78)
            print(f"[{label}] request_id={req['request_id']}")
            print(f"  actual format returned : {data['prefill_format']!r} "
                  f"(alias wire_format={data.get('wire_format')!r})")
            print(f"  raw prefill body bytes : {data['prefill_bytes_read']} "
                  f"(aliases bytes_read={data.get('bytes_read')}, "
                  f"raw_response_bytes={data.get('raw_response_bytes')})")
            print(f"  status={data['status']} "
                  f"reused={data['reused_prompt_tokens']} "
                  f"recomputed={data['recomputed_prompt_tokens']} "
                  f"batches={data['batches_received']}/{data['batches_expected']}")
            print(f"  elapsed decision={data['decision_elapsed_ms']}ms "
                  f"total={data['total_elapsed_ms']}ms client_wall={wall:.0f}ms")
            print(f"  continuation_text={data['continuation_text']!r}")

    if len(rows) == 2:
        (_, dc, _), (_, dn, _) = rows[0], rows[1]
        cb, nb = dc["prefill_bytes_read"], dn["prefill_bytes_read"]
        print("\n" + "=" * 78)
        print("TRANSPORT VOLUME COMPARISON (same 163-token request, complete handoff)")
        print(f"  compact kvcompact-1 : {cb:>8d} raw response bytes  "
              f"format={dc['prefill_format']}")
        print(f"  original NDJSON     : {nb:>8d} raw response bytes  "
              f"format={dn['prefill_format']}")
        if cb < nb:
            print(f"  compact is SMALLER by {nb - cb} bytes "
                  f"({(1 - cb / nb) * 100:.1f}% reduction, ratio {cb / nb:.3f})")
        else:
            print(f"  FAIL: compact ({cb}) is not smaller than NDJSON ({nb})")
            failures += 1
        if dc["continuation_token_ids"] != dn["continuation_token_ids"]:
            print("  FAIL: compact/ndjson continuations differ")
            failures += 1
        ref_ids, _ = greedy_generate(model, tokens, steps, batch_size=bs)
        if dc["continuation_token_ids"] != ref_ids:
            print("  FAIL: compact continuation != single-process greedy reference")
            failures += 1
        if dn["continuation_token_ids"] != ref_ids:
            print("  FAIL: ndjson continuation != single-process greedy reference")
            failures += 1
        if failures == 0:
            print("  CONSISTENCY: both formats match single-process greedy MATCH ✅")

    print("\n" + "=" * 78)
    if failures:
        print(f"COMPARE RESULT: {failures} check(s) failed")
        return 1
    print("COMPARE RESULT: size requirement and token consistency verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
