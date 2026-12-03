"""Compact binary wire protocol (``kvcompact-1``) for KV batch handoff.

The legacy NDJSON protocol (base64 float64 frames produced by
:mod:`app.kv_codec`) remains fully supported: callers can request it with
``prefill_format="ndjson"`` and old peers that only speak NDJSON are detected
in-band on the single stream request (no retry, so a completion never opens
more than one remote prefill stream).

The compact wire cuts transmission volume while staying lossless:

* every KV batch is one length-prefixed binary frame carrying the original
  float64 bytes of the per-layer K/V arrays -- no base64 inflation and no
  per-array JSON/shape envelopes;
* the prompt-last logits are sent **exactly once**, as a final-logits trailer
  attached to the *last* batch frame (the legacy stream emitted a logits
  vector on every batch plus a duplicate in ``done``);
* numeric payloads are the raw bytes of the shared model kernel outputs, so
  a received KV batch is bit-identical to the prefill process cache rows on
  the supported little-endian runtime.

Framing (all multi-byte integers little-endian)::

    offset  size  field
    0       4     magic = b"KVC1"
    4       1     protocol version = 1
    5       1     frame type (1=batch, 2=done, 3=error)
    6       2     flags (bit 0: batch payload ends with final prompt logits)
    8       4     seq
    12      4     start position
    16      4     end position
    20      8     payload length in bytes
    28      ..    payload

:func:`try_parse_frame` is buffer-based and never consumes a partial frame,
which makes the decoder correct under TCP segmentation (a frame split across
many chunks) and coalescing (several frames in one chunk); a complete batch
is returned to the orchestrator immediately.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

COMPACT_MAGIC = b"KVC1"
COMPACT_VERSION = 1
PROTOCOL_NAME = "kvcompact-1"
CONTENT_TYPE = "application/x-kv-compact"
CONTENT_TYPE_HEADER = "application/x-kv-compact; version=1"
WIRE_HEADER_NAME = "X-KV-Wire"

# Canonical format labels used in the public /complete response.
FORMAT_COMPACT = "compact"
FORMAT_NDJSON = "ndjson"
FORMAT_AUTO = "auto"

FRAME_BATCH = 1
FRAME_DONE = 2
FRAME_ERROR = 3

FLAG_FINAL_LOGITS = 0x0001

DTYPE_FLOAT64_LE = 1

# "<" = no struct padding; 4s + B + B + H + I + I + I + Q == 28 bytes.
_HEADER = struct.Struct("<4sBBHIIIQ")
HEADER_SIZE = _HEADER.size

# Generous guard against a corrupt/hostile length prefix (the largest legal
# batch is 128 tokens * 2 layers * 2(K/V) * 4 heads * 16 dims * 8 bytes,
# well below 1 MiB).
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024

# Accepted request-side spellings for the format selector.
_COMPACT_ALIASES = {
    "auto",  # default: offer compact, transparently fall back to NDJSON
    "compact",
    "compact-v1",
    "kvcompact",
    "kvcompact-1",
    "binary",
    "compact-binary",
    "c",
}
_NDJSON_ALIASES = {
    "ndjson",
    "ndjson-v1",
    "json",
    "legacy",
    "v1",
    "base64",
    "n",
}


class WireProtocolError(RuntimeError):
    """Raised when a compact byte stream violates the framing contract."""


def normalize_requested_format(value: str | None) -> str:
    """Normalize a caller-supplied format selector to ``auto``/``compact``/``ndjson``."""
    if value is None:
        return FORMAT_AUTO
    v = str(value).strip().lower().replace("_", "-")
    if v == "":
        return FORMAT_AUTO
    if v in _COMPACT_ALIASES:
        # "auto" stays auto; every other compact spelling requests compact.
        return FORMAT_AUTO if v == "auto" else FORMAT_COMPACT
    if v in _NDJSON_ALIASES:
        return FORMAT_NDJSON
    raise ValueError(
        f"unknown prefill format {value!r}; expected one of "
        "'auto', 'compact', 'ndjson'"
    )


def offer_wire_format(requested: str) -> str:
    """Map the public selector to the wire field sent to the prefill end.

    ``auto`` and ``compact`` both *offer* the compact protocol; the actual
    wire is detected from the response, so an old prefill that only knows
    NDJSON is used directly without a second request.
    """
    if requested == FORMAT_NDJSON:
        return FORMAT_NDJSON
    return FORMAT_COMPACT


# ----------------------------------------------------------------- arrays
def encode_binary_array(arr: np.ndarray) -> bytes:
    """Serialize an ndarray as a descriptor + raw C-order float64 bytes.

    Descriptor: ``ndim u8``, ``ndim`` little-endian ``u32`` shape dims,
    ``dtype_code u8`` (``1`` = little-endian float64), then the raw bytes.
    """
    a = np.ascontiguousarray(arr, dtype=np.float64)
    out = bytearray()
    out += struct.pack("<B", int(a.ndim))
    for dim in a.shape:
        out += struct.pack("<I", int(dim))
    out += struct.pack("<B", DTYPE_FLOAT64_LE)
    out += a.tobytes(order="C")
    return bytes(out)


def decode_binary_array(buf: bytes, offset: int) -> tuple[np.ndarray, int]:
    """Decode one :func:`encode_binary_array` value starting at ``offset``."""
    if offset + 1 > len(buf):
        raise WireProtocolError("truncated array descriptor (ndim)")
    ndim = buf[offset]
    offset += 1
    if ndim < 1 or ndim > 8:
        raise WireProtocolError(f"unsupported array ndim={ndim}")
    shape: list[int] = []
    for _ in range(ndim):
        if offset + 4 > len(buf):
            raise WireProtocolError("truncated array shape")
        shape.append(struct.unpack_from("<I", buf, offset)[0])
        offset += 4
    if offset + 1 > len(buf):
        raise WireProtocolError("truncated dtype code")
    dtype_code = buf[offset]
    offset += 1
    if dtype_code != DTYPE_FLOAT64_LE:
        raise WireProtocolError(f"unsupported dtype code {dtype_code}")
    count = 1
    for dim in shape:
        if dim <= 0:
            raise WireProtocolError(f"bad array shape {tuple(shape)}")
        count *= dim
    nbytes = count * 8
    if offset + nbytes > len(buf):
        raise WireProtocolError("truncated array payload")
    raw = buf[offset : offset + nbytes]
    offset += nbytes
    # "<f8" is the explicit little-endian float64; on the supported x86
    # runtime its bits are identical to np.float64.  ``.copy()`` makes the
    # decoded array writable and independent of the frame buffer.
    arr = np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
    return arr, offset


# ----------------------------------------------------------------- frames
def _pack_header(
    ftype: int,
    flags: int,
    seq: int,
    start: int,
    end: int,
    payload_len: int,
) -> bytes:
    return _HEADER.pack(
        COMPACT_MAGIC,
        COMPACT_VERSION,
        int(ftype),
        int(flags),
        int(seq),
        int(start),
        int(end),
        int(payload_len),
    )


def encode_batch_frame(
    seq: int,
    start: int,
    end: int,
    layer_k: list[np.ndarray],
    layer_v: list[np.ndarray],
    final_logits: np.ndarray | None = None,
) -> bytes:
    """Build one compact ``batch`` frame.

    K/V arrays are interleaved per layer (``k0, v0, k1, v1, ...``).  When
    ``final_logits`` is given (only for the stream's last batch) it is appended
    as the single prompt-last logits copy and ``FLAG_FINAL_LOGITS`` is set.
    """
    n_layers = len(layer_k)
    if n_layers == 0 or len(layer_v) != n_layers:
        raise ValueError("batch frame requires matching non-empty K/V layer lists")

    payload = bytearray(struct.pack("<B", 2 * n_layers))
    for layer in range(n_layers):
        payload += encode_binary_array(layer_k[layer])
        payload += encode_binary_array(layer_v[layer])

    flags = 0
    if final_logits is not None:
        flags |= FLAG_FINAL_LOGITS
        payload += encode_binary_array(final_logits)

    header = _pack_header(FRAME_BATCH, flags, seq, start, end, len(payload))
    return header + bytes(payload)


def encode_done_frame(
    *,
    prompt_len: int,
    num_batches: int,
    batch_size: int,
    elapsed_ms: float,
    **extra: Any,
) -> bytes:
    """Build the terminal ``done`` control frame (metadata only -- no logits)."""
    meta: dict[str, Any] = {
        "type": "done",
        "prompt_len": int(prompt_len),
        "batch_size": int(batch_size),
        "num_batches": int(num_batches),
        "elapsed_ms": round(float(elapsed_ms), 3),
    }
    meta.update(extra)
    payload = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _pack_header(FRAME_DONE, 0, 0, 0, int(prompt_len), len(payload)) + payload


def encode_error_frame(message: str) -> bytes:
    """Build a terminal ``error`` control frame."""
    payload = json.dumps(
        {"type": "error", "error": str(message)}, separators=(",", ":")
    ).encode("utf-8")
    return _pack_header(FRAME_ERROR, 0, 0, 0, 0, len(payload)) + payload


@dataclass(frozen=True)
class ParsedFrame:
    ftype: int
    flags: int
    seq: int
    start: int
    end: int
    payload: bytes
    total_len: int


def try_parse_frame(buf: bytes | bytearray) -> ParsedFrame | None:
    """Parse one frame from the front of ``buf``.

    Returns ``None`` when the header or the declared payload has not arrived
    yet (the caller must keep buffering).  Raises :class:`WireProtocolError`
    on a bad magic/version or an implausible length.  A parsed frame's
    ``total_len`` is the number of bytes to consume from the buffer.
    """
    if len(buf) < HEADER_SIZE:
        return None
    magic, version, ftype, flags, seq, start, end, payload_len = _HEADER.unpack_from(buf, 0)
    if magic != COMPACT_MAGIC:
        raise WireProtocolError("bad compact frame magic")
    if version != COMPACT_VERSION:
        raise WireProtocolError(f"unsupported compact protocol version {version}")
    if payload_len > MAX_PAYLOAD_BYTES:
        raise WireProtocolError(f"frame payload length {payload_len} exceeds limit")
    total_len = HEADER_SIZE + payload_len
    if len(buf) < total_len:
        return None
    return ParsedFrame(
        ftype=int(ftype),
        flags=int(flags),
        seq=int(seq),
        start=int(start),
        end=int(end),
        payload=bytes(buf[HEADER_SIZE:total_len]),
        total_len=total_len,
    )


def parse_batch_payload(
    frame: ParsedFrame,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None]:
    """Decode a ``batch`` frame payload into ``(ks, vs, final_logits)``."""
    if frame.ftype != FRAME_BATCH:
        raise WireProtocolError(f"expected batch frame, got type {frame.ftype}")
    buf = frame.payload
    if len(buf) < 1:
        raise WireProtocolError("empty batch payload")
    n_arrays = buf[0]
    offset = 1
    arrays: list[np.ndarray] = []
    for _ in range(n_arrays):
        arr, offset = decode_binary_array(buf, offset)
        arrays.append(arr)
    final_logits: np.ndarray | None = None
    if frame.flags & FLAG_FINAL_LOGITS:
        final_logits, offset = decode_binary_array(buf, offset)
    if offset != len(buf):
        raise WireProtocolError(f"batch payload has {len(buf) - offset} unconsumed bytes")
    if n_arrays == 0 or n_arrays % 2 != 0:
        raise WireProtocolError(f"expected K/V array pairs, got {n_arrays} arrays")
    n_layers = n_arrays // 2
    layer_k = [arrays[2 * i] for i in range(n_layers)]
    layer_v = [arrays[2 * i + 1] for i in range(n_layers)]
    return layer_k, layer_v, final_logits


def parse_control_payload(frame: ParsedFrame) -> dict[str, Any]:
    """Decode a ``done``/``error`` control frame's JSON payload."""
    try:
        meta = json.loads(frame.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WireProtocolError(f"invalid control frame JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise WireProtocolError("control frame payload must be a JSON object")
    return meta


def decode_all_frames(data: bytes) -> list[ParsedFrame]:
    """Decode a complete compact byte string (used by tests / measurements)."""
    frames: list[ParsedFrame] = []
    buf = bytes(data)
    while buf:
        frame = try_parse_frame(buf)
        if frame is None:
            raise WireProtocolError("truncated compact byte stream")
        frames.append(frame)
        buf = buf[frame.total_len:]
    return frames
