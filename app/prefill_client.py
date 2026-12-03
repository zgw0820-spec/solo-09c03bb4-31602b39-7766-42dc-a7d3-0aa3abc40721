"""HTTP client for the prefill service's KV-batch stream.

One ``POST /prefill/stream`` exchange per completion -- format negotiation is
in-band, so a new decode end talking to an old prefill end transparently uses
the original NDJSON without opening a second request (the "at most one remote
prefill per completion" rule).

The client reads the raw response body as bytes and maintains a small
reassembly buffer:

* compact (``kvcompact-1``): length-prefixed binary frames are parsed as soon
  as a full frame is buffered -- a batch is handed to the orchestrator
  immediately, regardless of TCP split/coalesce boundaries;
* legacy NDJSON: lines are extracted from the same byte buffer, so split or
  merged ``\\n``-delimited records are handled identically.

Every byte yielded by the response body iterator is counted in
:attr:`bytes_read`; bytes belonging to a partially received batch when the
orchestrator's deadline fires or the stream breaks are counted too ("half
batches count").  The shared httpx client requests ``Accept-Encoding:
identity`` so the counter equals the on-wire response body octets.
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from . import wire


class PrefillTransportError(RuntimeError):
    """Raised when the prefill endpoint cannot be used (bad status / framing)."""


class HttpPrefillStream:
    """One streamed ``POST /prefill/stream`` exchange.

    The orchestrator drives ``open()`` / ``next_envelope()`` with its own
    deadline and always calls ``aclose()``, which cancels/closes the upstream
    connection (so a delayed tail batch can never be applied after takeover).

    ``next_envelope`` returns logical envelopes compatible with the
    orchestrator:

    * legacy NDJSON -> the parsed JSON dict (base64 codec frames);
    * compact -> ``{"type": "batch", "wire": "compact", "ks": [...],
      "vs": [...], "final_logits": ndarray | None, ...}`` or a compact
      ``done``/``error`` dict.
    """

    def __init__(self, client: httpx.AsyncClient, payload: dict[str, Any]):
        self._client = client
        self._payload = payload
        self._cm: Any = None
        self._response: httpx.Response | None = None
        self._byte_iter: Any = None
        self._buffer = b""
        self._closed = False
        # Actual wire format detected from headers / first magic bytes.
        self.wire_format: str | None = None  # "compact" | "ndjson"
        # Raw response-body bytes consumed from the HTTP iterator.
        self.bytes_read: int = 0
        self._mode: str | None = None

    async def open(self) -> None:
        self._cm = self._client.stream("POST", "/prefill/stream", json=self._payload)
        self._response = await self._cm.__aenter__()
        if self._response.status_code != 200:
            body = await self._response.aread()
            raise PrefillTransportError(
                f"prefill returned HTTP {self._response.status_code}: {body[:200]!r}"
            )
        self._byte_iter = self._response.aiter_bytes()

        # Fast path: trust the advertised content type; magic sniffing below
        # remains authoritative if a proxy strips/rewrites the header.
        content_type = self._response.headers.get("content-type", "")
        if wire.CONTENT_TYPE in content_type or "x-kv-compact" in content_type:
            self._mode = wire.FORMAT_COMPACT
            self.wire_format = wire.FORMAT_COMPACT
        elif "ndjson" in content_type:
            self._mode = wire.FORMAT_NDJSON
            self.wire_format = wire.FORMAT_NDJSON

    async def _fill(self) -> None:
        """Pull one raw body chunk into the reassembly buffer and count it."""
        if self._byte_iter is None:
            raise PrefillTransportError("stream is not open")
        chunk = await self._byte_iter.__anext__()
        if chunk:
            self.bytes_read += len(chunk)
            self._buffer += chunk

    async def _detect_mode(self) -> None:
        if self._mode is not None:
            return
        # Need at least the 4-byte magic / first JSON character.
        while len(self._buffer) < 4:
            await self._fill()
        if self._buffer[: len(wire.COMPACT_MAGIC)] == wire.COMPACT_MAGIC:
            self._mode = wire.FORMAT_COMPACT
            self.wire_format = wire.FORMAT_COMPACT
        else:
            self._mode = wire.FORMAT_NDJSON
            self.wire_format = wire.FORMAT_NDJSON

    async def next_envelope(self) -> dict[str, Any]:
        if self._byte_iter is None:
            raise PrefillTransportError("stream is not open")
        await self._detect_mode()
        if self._mode == wire.FORMAT_COMPACT:
            return await self._next_compact()
        return await self._next_ndjson()

    # ----------------------------------------------------------- compact
    async def _next_compact(self) -> dict[str, Any]:
        while True:
            frame = wire.try_parse_frame(self._buffer)
            if frame is not None:
                self._buffer = self._buffer[frame.total_len :]
                return self._frame_to_envelope(frame)
            # Header or payload incomplete: wait for the next raw chunk.
            try:
                await self._fill()
            except StopAsyncIteration:
                if self._buffer:
                    raise PrefillTransportError(
                        "compact prefill stream ended with a partial frame "
                        f"({len(self._buffer)} buffered byte(s))"
                    ) from None
                raise StopAsyncIteration

    @staticmethod
    def _frame_to_envelope(frame: wire.ParsedFrame) -> dict[str, Any]:
        if frame.ftype == wire.FRAME_BATCH:
            layer_k, layer_v, final_logits = wire.parse_batch_payload(frame)
            env: dict[str, Any] = {
                "type": "batch",
                "wire": wire.FORMAT_COMPACT,
                "seq": frame.seq,
                "start": frame.start,
                "end": frame.end,
                "ks": layer_k,
                "vs": layer_v,
            }
            if final_logits is not None:
                env["final_logits"] = final_logits
            return env
        if frame.ftype == wire.FRAME_DONE:
            meta = wire.parse_control_payload(frame)
            return {"type": "done", "wire": wire.FORMAT_COMPACT, **meta}
        if frame.ftype == wire.FRAME_ERROR:
            meta = wire.parse_control_payload(frame)
            return {
                "type": "error",
                "wire": wire.FORMAT_COMPACT,
                "error": str(meta.get("error", "compact prefill error")),
            }
        raise PrefillTransportError(f"unknown compact frame type {frame.ftype}")

    # ------------------------------------------------------------- NDJSON
    async def _next_ndjson(self) -> dict[str, Any]:
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line = self._buffer[:newline].strip()
                self._buffer = self._buffer[newline + 1 :]
                if line:
                    try:
                        return json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise PrefillTransportError(
                            f"bad NDJSON envelope: {exc}"
                        ) from exc
                # Blank line (keepalive/formatting): keep scanning.
                continue
            try:
                await self._fill()
            except StopAsyncIteration:
                # Lenient final record without a trailing newline.
                line = self._buffer.strip()
                self._buffer = b""
                if line:
                    try:
                        return json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise PrefillTransportError(f"bad NDJSON envelope: {exc}") from exc
                raise StopAsyncIteration

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                # Closing a cancelled/broken stream can raise; the orchestrator
                # has already made its takeover decision.
                pass
