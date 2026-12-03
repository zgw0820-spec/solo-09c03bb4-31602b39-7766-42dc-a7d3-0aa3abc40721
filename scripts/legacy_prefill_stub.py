"""Old-version prefill simulator for mixed-version interop checks.

This stand-alone stub deliberately implements ONLY the original NDJSON
protocol (the baseline shipped in the first delivery): every batch carries
base64 KV plus its own ``tail_logits`` and the terminal ``done`` repeats the
prompt-last logits.  It does not know ``wire_format`` / compact frames --
extra JSON fields are ignored exactly as an old Pydantic service would.

Use it to prove the updated decode end transparently falls back to NDJSON
when "either end is old"::

    # terminal 1: old prefill on :8002
    PYTHONPATH=.pylibs:. python3 scripts/legacy_prefill_stub.py --port 8002
    # terminal 2: updated decode API pointed at the old end
    PREFILL_BASE_URL=http://127.0.0.1:8002 PYTHONPATH=.pylibs:. \\
        python3 -m uvicorn app.api_server:app --host 127.0.0.1 --port 8000
    # terminal 3:
    curl -sS localhost:8000/healthz
    curl -sS -X POST localhost:8000/complete -H 'Content-Type: application/json' \\
        --data @examples/requests/normal.json | jq '{prefill_format,
        prefill_bytes_read, status, reused_prompt_tokens}'

The response must show ``prefill_format == "ndjson"`` even though the decode
default offers compact, and the continuation must still match the reference.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.kv_codec import encode_array, encode_kv_batch  # noqa: E402
from app.model import CausalLM, KVCache  # noqa: E402


class LegacyPrefillRequest(BaseModel):
    """The original contract; unknown fields (wire_format, ...) are ignored."""

    request_id: str
    tokens: list[int] = Field(min_length=1, max_length=config.MAX_PROMPT_TOKENS)
    batch_size: int = Field(8, ge=1, le=config.MAX_BATCH_SIZE)
    interval_ms: float = Field(0.0, ge=0, le=10_000)
    tail_delay_ms: float = Field(0.0, ge=0, le=60_000)
    disconnect_after_batches: int | None = Field(None, ge=0, le=10_000)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = CausalLM.load(config.weights_path())
    print("[legacy-stub] old NDJSON-only prefill ready "
          f"sha={app.state.model.weights_sha256()[:16]}", flush=True)
    yield


app = FastAPI(title="Legacy NDJSON Prefill Stub", version="0.9.0-old", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict:
    return {
        "status": "ok",
        "service": "prefill-legacy-stub",
        "version": "0.9.0-old",
        "wire_protocols": ["ndjson-v1"],
        "model_loaded": getattr(app.state, "model", None) is not None,
    }


@app.post("/prefill/stream")
async def prefill_stream(req: LegacyPrefillRequest) -> StreamingResponse:
    model: CausalLM = app.state.model
    bounds = [(lo, min(lo + req.batch_size, len(req.tokens)))
              for lo in range(0, len(req.tokens), req.batch_size)]
    started = time.perf_counter()

    async def envelopes() -> AsyncIterator[bytes]:
        cache = KVCache(model.cfg)
        last_logits = None
        try:
            for seq, (start, end) in enumerate(bounds):
                if (
                    req.disconnect_after_batches is not None
                    and seq >= req.disconnect_after_batches
                ):
                    print(f"[legacy-stub] simulated disconnect after {seq} batches",
                          flush=True)
                    return
                if seq > 0 and req.interval_ms > 0:
                    await asyncio.sleep(req.interval_ms / 1000.0)
                if seq == len(bounds) - 1 and req.tail_delay_ms > 0:
                    await asyncio.sleep(req.tail_delay_ms / 1000.0)

                logits = await asyncio.to_thread(
                    model.prefill_chunk, req.tokens[start:end], cache
                )
                last_logits = logits
                rows = end - start
                ck = [cache.k[l][cache.length - rows:cache.length].copy()
                      for l in range(model.cfg.n_layers)]
                cv = [cache.v[l][cache.length - rows:cache.length].copy()
                      for l in range(model.cfg.n_layers)]
                env = {
                    "type": "batch",
                    "request_id": req.request_id,
                    "seq": seq,
                    "start": start,
                    "end": end,
                    "layers": encode_kv_batch(ck, cv),
                    "tail_logits": encode_array(logits),  # old: logits every batch
                }
                yield (json.dumps(env, separators=(",", ":")) + "\n").encode()

            done = {
                "type": "done",
                "request_id": req.request_id,
                "prompt_len": len(req.tokens),
                "batch_size": req.batch_size,
                "num_batches": len(bounds),
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "last_logits": encode_array(last_logits),  # old: duplicate copy
            }
            yield (json.dumps(done, separators=(",", ":")) + "\n").encode()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            err = {"type": "error", "request_id": req.request_id,
                   "error": f"{type(exc).__name__}: {exc}"}
            yield (json.dumps(err, separators=(",", ":")) + "\n").encode()

    return StreamingResponse(
        envelopes(), media_type="application/x-ndjson; charset=utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Old NDJSON-only prefill stub")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
