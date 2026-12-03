"""Independent prefill service (the first end of the two-service setup).

Loads the fixed-weight NumPy model once and serves
``POST /prefill/stream`` with two wire protocols selected by the request
field ``wire_format``:

* ``ndjson`` (default, the original protocol): ``application/x-ndjson``, one
  JSON envelope per batch with base64 float64 KV *and* per-batch tail logits,
  plus a terminal ``done`` carrying the prompt-last logits again.  This is
  the compatibility path for old decode ends and for callers requesting
  the original format for a size comparison.
* ``compact`` (``kvcompact-1``, see :mod:`app.wire`): ``application/x-kv-compact``
  length-prefixed binary frames -- raw float64 KV per batch, lossless, with the
  single prompt-last logits copy attached to the final batch frame and a
  metadata-only terminal ``done``.

Demo fault hooks (forwarded by the decode API from ``prefill_options``):

* ``interval_ms``         -- pause before batches after the first (streams
                             batches visibly over time);
* ``tail_delay_ms``       -- extra pause before the final batch (the
                             "delayed tail segment" example);
* ``disconnect_after_batches`` -- close the stream after emitting that many
                             batches without a terminal done (transport
                             drop example);
* ``drop_done_after_last`` -- emit all batches (the last one carrying the
                             only prompt-last logits in compact mode) and close
                             without the terminal end frame.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from . import config, wire
from .kv_codec import encode_array, encode_kv_batch
from .model import CausalLM, KVCache
from .schemas import PrefillStreamRequest

logger = logging.getLogger("prefill")

BATCH_CONTENT_TYPE = "application/x-ndjson; charset=utf-8"


class _SimulatedStreamDrop(Exception):
    """Fault hook: the stream must close after N batches without a terminal frame."""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = CausalLM.load(config.weights_path())
    logger.info(
        "prefill model loaded: %s sha=%s; wires=%s",
        app.state.model.model_info()["name"],
        app.state.model.weights_sha256()[:16],
        ["ndjson-v1", wire.PROTOCOL_NAME],
    )
    yield


app = FastAPI(
    title="WorkOrder Prefill Service",
    version="1.1.0",
    description=(
        "Independent NumPy causal-attention prefill process streaming KV "
        "batches: original NDJSON (base64) and compact kvcompact-1 binary."
    ),
    lifespan=lifespan,
)


@app.get("/healthz")
async def healthz() -> dict:
    model = getattr(app.state, "model", None)
    return {
        "status": "ok",
        "service": "prefill",
        "version": "1.1.0",
        "wire_protocols": ["ndjson-v1", wire.PROTOCOL_NAME],
        "compact_content_type": wire.CONTENT_TYPE,
        "model_loaded": model is not None,
        "model": model.model_info() if model is not None else None,
    }


@app.get("/")
async def root() -> dict:
    return {
        "service": "prefill",
        "endpoints": ["GET /healthz", "POST /prefill/stream"],
        "wires": {"ndjson": "application/x-ndjson", "compact": wire.CONTENT_TYPE},
    }


def _chunk_bounds(total: int, batch_size: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + batch_size, total)) for lo in range(0, total, batch_size)]


def _json_dumps(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


@app.post("/prefill/stream")
async def prefill_stream(req: PrefillStreamRequest) -> StreamingResponse:
    model: CausalLM = app.state.model
    tokens = req.tokens
    bounds = _chunk_bounds(len(tokens), req.batch_size)
    started = time.perf_counter()

    if req.wire_format == wire.FORMAT_COMPACT:
        return StreamingResponse(
            _compact_envelopes(req, model, tokens, bounds, started),
            media_type=wire.CONTENT_TYPE,
            headers={wire.WIRE_HEADER_NAME: wire.PROTOCOL_NAME},
        )
    return StreamingResponse(
        _ndjson_envelopes(req, model, tokens, bounds, started),
        media_type=BATCH_CONTENT_TYPE,
    )


async def _iter_batches(
    req: PrefillStreamRequest,
    model: CausalLM,
    tokens: list[int],
    bounds: list[tuple[int, int]],
) -> AsyncIterator[tuple[int, int, int, list, list, object]]:
    """Shared chunk compute + fault timing.

    Yields ``(seq, start, end, chunk_k, chunk_v, logits)`` for every emitted
    batch and implements the disconnect/delay hooks.  CPU-bound NumPy work
    runs in a worker thread; the per-request cache is local.
    """
    cache = KVCache(model.cfg)
    for seq, (start, end) in enumerate(bounds):
        # Simulated transport drop: emit exactly N batches then close the
        # connection with no terminal frame.
        if (
            req.disconnect_after_batches is not None
            and seq >= req.disconnect_after_batches
        ):
            logger.warning(
                "request %s: simulated disconnect after %d batches",
                req.request_id,
                req.disconnect_after_batches,
            )
            raise _SimulatedStreamDrop(req.disconnect_after_batches)

        if seq > 0 and req.interval_ms > 0:
            await asyncio.sleep(req.interval_ms / 1000.0)
        if seq == len(bounds) - 1 and req.tail_delay_ms > 0:
            logger.info(
                "request %s: delaying final batch by %.0f ms",
                req.request_id,
                req.tail_delay_ms,
            )
            await asyncio.sleep(req.tail_delay_ms / 1000.0)

        chunk = tokens[start:end]
        logits = await asyncio.to_thread(model.prefill_chunk, chunk, cache)

        batch_rows = end - start
        chunk_k = [
            cache.k[layer][cache.length - batch_rows : cache.length].copy()
            for layer in range(model.cfg.n_layers)
        ]
        chunk_v = [
            cache.v[layer][cache.length - batch_rows : cache.length].copy()
            for layer in range(model.cfg.n_layers)
        ]
        yield seq, start, end, chunk_k, chunk_v, logits


async def _ndjson_envelopes(
    req: PrefillStreamRequest,
    model: CausalLM,
    tokens: list[int],
    bounds: list[tuple[int, int]],
    started: float,
) -> AsyncIterator[bytes]:
    """Original NDJSON protocol: per-batch KV + per-batch tail logits, done
    with a duplicate prompt-last logits (kept byte-for-byte as the baseline)."""
    last_logits = None
    try:
        async for seq, start, end, chunk_k, chunk_v, logits in _iter_batches(
            req, model, tokens, bounds
        ):
            last_logits = logits
            envelope = {
                "type": "batch",
                "request_id": req.request_id,
                "seq": seq,
                "start": start,
                "end": end,
                "layers": encode_kv_batch(chunk_k, chunk_v),
                "tail_logits": encode_array(logits),
            }
            yield (_json_dumps(envelope) + "\n").encode("utf-8")

        if req.drop_done_after_last:
            logger.warning(
                "request %s: all %d batches emitted; dropping terminal done",
                req.request_id,
                len(bounds),
            )
            return

        done = {
            "type": "done",
            "request_id": req.request_id,
            "prompt_len": len(tokens),
            "batch_size": req.batch_size,
            "num_batches": len(bounds),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "last_logits": encode_array(last_logits),
        }
        yield (_json_dumps(done) + "\n").encode("utf-8")
    except _SimulatedStreamDrop:
        # Expected transport-drop simulation: no terminal frame, close now.
        return
    except asyncio.CancelledError:
        # Decode side closed the stream after takeover/timeout: expected.
        logger.info("request %s: stream cancelled by decode side", req.request_id)
        raise
    except Exception as exc:  # noqa: BLE001 - report any model error as envelope
        logger.exception("prefill failed for request %s", req.request_id)
        error = {
            "type": "error",
            "request_id": req.request_id,
            "error": f"{type(exc).__name__}: {exc}",
        }
        yield (_json_dumps(error) + "\n").encode("utf-8")


async def _compact_envelopes(
    req: PrefillStreamRequest,
    model: CausalLM,
    tokens: list[int],
    bounds: list[tuple[int, int]],
    started: float,
) -> AsyncIterator[bytes]:
    """Compact kvcompact-1 stream: binary KV frames + one final logits copy."""
    try:
        last_seq = len(bounds) - 1
        async for seq, start, end, chunk_k, chunk_v, logits in _iter_batches(
            req, model, tokens, bounds
        ):
            # The prompt-last logits are sent exactly once: attached to the
            # final batch frame.  Because the frame is atomic on the decode
            # side, losing the terminal done after this batch still permits
            # direct continuation with zero recomputation.
            final_logits = logits if seq == last_seq else None
            frame = wire.encode_batch_frame(
                seq=seq,
                start=start,
                end=end,
                layer_k=chunk_k,
                layer_v=chunk_v,
                final_logits=final_logits,
            )
            yield frame

        if req.drop_done_after_last:
            logger.warning(
                "request %s: compact all %d batches emitted; dropping terminal done",
                req.request_id,
                len(bounds),
            )
            return

        yield wire.encode_done_frame(
            prompt_len=len(tokens),
            num_batches=len(bounds),
            batch_size=req.batch_size,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            request_id=req.request_id,
        )
    except _SimulatedStreamDrop:
        # Expected transport-drop simulation: no terminal frame, close now.
        return
    except asyncio.CancelledError:
        logger.info("request %s: compact stream cancelled by decode side", req.request_id)
        raise
    except Exception as exc:  # noqa: BLE001 - report any model error as a frame
        logger.exception("compact prefill failed for request %s", req.request_id)
        try:
            yield wire.encode_error_frame(f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
