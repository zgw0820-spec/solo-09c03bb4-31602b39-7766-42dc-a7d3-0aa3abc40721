"""Measure raw prefill response-body bytes for both wire formats directly.

This hits the prefill service (``PREFILL_BASE_URL``, default
``http://127.0.0.1:8001``) with the shipped 163-token work-order prompt and
counts every raw response body octet for ``wire_format=compact`` and
``wire_format=ndjson``.  It is the protocol-level counterpart of
``examples/compare_transport.py`` (which measures the same bytes through the
decode API's ``/complete`` counters).

Usage:
    PYTHONPATH=.pylibs:. python3 scripts/compare_wire_bytes.py
    PREFILL_BASE_URL=http://localhost:8001 python3 scripts/compare_wire_bytes.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.tokenizer import DEFAULT_TOKENIZER, WORKORDER_PROMPT  # noqa: E402


async def measure(client: httpx.AsyncClient, base: str, wire_format: str, tokens: list[int]) -> int:
    payload = {
        "request_id": f"wire-measure-{wire_format}",
        "tokens": tokens,
        "batch_size": 8,
        "wire_format": wire_format,
    }
    total = 0
    content_type = ""
    async with client.stream("POST", f"{base}/prefill/stream", json=payload) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
    print(f"  {wire_format:<8} content-type={content_type:<38} body_bytes={total}")
    return total


async def main_async() -> int:
    base = os.environ.get("PREFILL_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
    tokens = DEFAULT_TOKENIZER.encode(WORKORDER_PROMPT)
    print(f"# direct wire measurement against {base}  prompt_tokens={len(tokens)} batch_size=8")
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0), headers={"Accept-Encoding": "identity"}
    ) as client:
        try:
            health = await client.get(f"{base}/healthz", timeout=5)
            print(f"# health {health.status_code}: {health.json().get('wire_protocols')}")
        except Exception as exc:  # noqa: BLE001
            print(f"!! prefill at {base} unreachable: {type(exc).__name__}: {exc}")
            print("   start the stack first: docker compose up --build  or  bash scripts/run_local_stack.sh")
            return 2
        compact_bytes = await measure(client, base, "compact", tokens)
        ndjson_bytes = await measure(client, base, "ndjson", tokens)

    print("\n================ direct wire volume comparison ================")
    print(f"compact kvcompact-1 : {compact_bytes:>8d} bytes")
    print(f"original NDJSON    : {ndjson_bytes:>8d} bytes")
    if compact_bytes < ndjson_bytes:
        print(f"reduction          : {(1 - compact_bytes / ndjson_bytes) * 100:.1f}% "
              f"(ratio {compact_bytes / ndjson_bytes:.3f})")
        return 0
    print("FAIL: compact body is not smaller")
    return 1


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
