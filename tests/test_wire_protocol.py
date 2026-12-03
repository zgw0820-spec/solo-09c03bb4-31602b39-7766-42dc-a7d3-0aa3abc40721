"""Tests for the compact ``kvcompact-1`` wire and the dual-format client.

Covers:

* bit-exact array/frame round trips;
* buffer parser correctness under 1-byte splits and multi-frame coalescing;
* the compact body being strictly smaller than the original NDJSON for the
  shipped 163-token work-order request, with exactly one logits copy;
* ``HttpPrefillStream`` + ``run_completion`` over a real httpx transport
  (MockTransport) with adversarial chunk boundaries, half-batch truncation
  and an old NDJSON-only peer that ignores the compact offer;
* the one-request-per-completion rule.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import numpy as np
import pytest

from app import wire
from app.kv_codec import encode_array, encode_kv_batch
from app.model import CausalLM, KVCache, greedy_decode, greedy_generate
from app.orchestrator import CompletionParams, run_completion
from app.prefill_client import HttpPrefillStream
from app.tokenizer import DEFAULT_TOKENIZER, WORKORDER_PROMPT


# --------------------------------------------------------------------- codec
def _random_kv(model: CausalLM, batch: int, rng: np.random.Generator):
    ks = [
        rng.normal(size=(batch, model.cfg.n_heads, model.cfg.head_dim)).astype(np.float64)
        for _ in range(model.cfg.n_layers)
    ]
    vs = [
        rng.normal(size=(batch, model.cfg.n_heads, model.cfg.head_dim)).astype(np.float64)
        for _ in range(model.cfg.n_layers)
    ]
    return ks, vs


def test_binary_array_roundtrip_is_bit_exact():
    rng = np.random.default_rng(11)
    arr = rng.normal(size=(8, 4, 16)).astype(np.float64)
    blob = wire.encode_binary_array(arr)
    back, offset = wire.decode_binary_array(blob, 0)
    assert offset == len(blob)
    assert back.shape == arr.shape
    assert back.dtype == np.float64
    assert back.tobytes() == arr.tobytes()


def test_batch_frame_roundtrip_with_single_final_logits(model: CausalLM):
    rng = np.random.default_rng(12)
    ks, vs = _random_kv(model, 8, rng)
    logits = rng.normal(size=(model.cfg.vocab_size,)).astype(np.float64)

    frame = wire.encode_batch_frame(3, 24, 32, ks, vs, final_logits=logits)
    parsed = wire.try_parse_frame(frame)
    assert parsed is not None
    assert parsed.ftype == wire.FRAME_BATCH
    assert parsed.flags & wire.FLAG_FINAL_LOGITS
    assert (parsed.seq, parsed.start, parsed.end) == (3, 24, 32)
    assert parsed.total_len == len(frame)

    out_k, out_v, out_logits = wire.parse_batch_payload(parsed)
    assert len(out_k) == model.cfg.n_layers
    for a, b in zip(ks, out_k):
        assert a.tobytes() == b.tobytes()
    for a, b in zip(vs, out_v):
        assert a.tobytes() == b.tobytes()
    assert out_logits is not None
    assert out_logits.tobytes() == logits.tobytes()

    # Non-final batch carries no logits trailer.
    frame0 = wire.encode_batch_frame(0, 0, 8, ks, vs)
    p0 = wire.try_parse_frame(frame0)
    assert p0 is not None and p0.flags == 0
    k0, v0, lg0 = wire.parse_batch_payload(p0)
    assert lg0 is None and len(k0) == model.cfg.n_layers


def test_parser_handles_one_byte_splits_and_merged_frames(model: CausalLM):
    rng = np.random.default_rng(13)
    ks, vs = _random_kv(model, 8, rng)
    f0 = wire.encode_batch_frame(0, 0, 8, ks, vs)
    f1 = wire.encode_batch_frame(1, 8, 16, ks, vs)
    fdone = wire.encode_done_frame(
        prompt_len=16, num_batches=2, batch_size=8, elapsed_ms=1.0
    )

    # One byte at a time: a frame is only returned once fully buffered.
    buf = b""
    got: list[wire.ParsedFrame] = []
    for chunk in [f0[i : i + 1] for i in range(len(f0))]:
        buf += chunk
        frame = wire.try_parse_frame(buf)
        if frame is not None:
            got.append(frame)
            buf = buf[frame.total_len :]
    assert len(got) == 1 and got[0].seq == 0 and buf == b""

    # Coalesced stream: two+ frames in one buffer parse sequentially and the
    # parser never consumes bytes belonging to the next frame.
    merged = f0 + f1 + fdone
    buf = merged
    seqs: list[int] = []
    types: list[int] = []
    while buf:
        frame = wire.try_parse_frame(buf)
        assert frame is not None  # every frame is complete in the merged blob
        types.append(frame.ftype)
        seqs.append(frame.seq)
        buf = buf[frame.total_len :]
    assert types == [wire.FRAME_BATCH, wire.FRAME_BATCH, wire.FRAME_DONE]
    assert seqs == [0, 1, 0]

    # Partial header/payload -> None, no consumption.
    assert wire.try_parse_frame(f0[: wire.HEADER_SIZE - 1]) is None
    partial = f0[: wire.HEADER_SIZE + 10]
    assert wire.try_parse_frame(partial) is None


def test_bad_magic_and_oversize_length_rejected():
    # Bad magic with a full 28-byte header.
    bad_magic = b"XXXX" + wire._HEADER.pack(
        wire.COMPACT_MAGIC, wire.COMPACT_VERSION, wire.FRAME_BATCH, 0, 0, 0, 0, 0
    )[4:]
    with pytest.raises(wire.WireProtocolError, match="magic"):
        wire.try_parse_frame(bad_magic)

    # Valid magic/version but an implausible payload length -> rejected even
    # though the declared payload has not arrived.
    huge = wire._HEADER.pack(
        wire.COMPACT_MAGIC,
        wire.COMPACT_VERSION,
        wire.FRAME_BATCH,
        0,
        0,
        0,
        0,
        10**12,
    )
    with pytest.raises(wire.WireProtocolError, match="exceeds limit"):
        wire.try_parse_frame(huge)

    # A buffer shorter than the header simply means "need more bytes".
    assert wire.try_parse_frame(wire.COMPACT_MAGIC + b"\x01") is None


# ------------------------------------------------------- wire size comparison
def _build_ndjson_body(model: CausalLM, tokens: list[int], batch_size: int) -> bytes:
    cache = KVCache(model.cfg)
    bounds = [(lo, min(lo + batch_size, len(tokens))) for lo in range(0, len(tokens), batch_size)]
    chunks: list[bytes] = []
    last_logits = None
    for seq, (start, end) in enumerate(bounds):
        logits = model.prefill_chunk(tokens[start:end], cache)
        last_logits = logits
        rows = end - start
        ck = [cache.k[l][cache.length - rows : cache.length].copy() for l in range(model.cfg.n_layers)]
        cv = [cache.v[l][cache.length - rows : cache.length].copy() for l in range(model.cfg.n_layers)]
        env = {
            "type": "batch",
            "seq": seq,
            "start": start,
            "end": end,
            "layers": encode_kv_batch(ck, cv),
            "tail_logits": encode_array(logits),
        }
        chunks.append((json.dumps(env, separators=(",", ":")) + "\n").encode())
    done = {
        "type": "done",
        "prompt_len": len(tokens),
        "batch_size": batch_size,
        "num_batches": len(bounds),
        "last_logits": encode_array(last_logits),
    }
    chunks.append((json.dumps(done, separators=(",", ":")) + "\n").encode())
    return b"".join(chunks)


def _build_compact_body(
    model: CausalLM,
    tokens: list[int],
    batch_size: int,
    *,
    drop_done: bool = False,
) -> bytes:
    cache = KVCache(model.cfg)
    bounds = [(lo, min(lo + batch_size, len(tokens))) for lo in range(0, len(tokens), batch_size)]
    frames: list[bytes] = []
    for seq, (start, end) in enumerate(bounds):
        logits = model.prefill_chunk(tokens[start:end], cache)
        rows = end - start
        ck = [cache.k[l][cache.length - rows : cache.length].copy() for l in range(model.cfg.n_layers)]
        cv = [cache.v[l][cache.length - rows : cache.length].copy() for l in range(model.cfg.n_layers)]
        final = logits if seq == len(bounds) - 1 else None
        frames.append(wire.encode_batch_frame(seq, start, end, ck, cv, final_logits=final))
    if not drop_done:
        frames.append(
            wire.encode_done_frame(
                prompt_len=len(tokens),
                num_batches=len(bounds),
                batch_size=batch_size,
                elapsed_ms=0.0,
            )
        )
    return b"".join(frames)


def test_compact_body_smaller_than_ndjson_and_single_logits(model: CausalLM):
    tokens = DEFAULT_TOKENIZER.encode(WORKORDER_PROMPT)
    assert len(tokens) == 163
    bs = 8
    ndjson_body = _build_ndjson_body(model, tokens, bs)
    compact_body = _build_compact_body(model, tokens, bs)

    ratio = len(compact_body) / len(ndjson_body)
    reduction = 1.0 - ratio
    print(
        f"\n[wire-size] prompt={len(tokens)} bs={bs} "
        f"ndjson={len(ndjson_body)} bytes compact={len(compact_body)} bytes "
        f"ratio={ratio:.3f} reduction={reduction:.1%}"
    )
    # Hard requirement from the work order: same complete handoff, compact body
    # must be strictly smaller; margin guards against trivial framing regressions.
    assert compact_body < ndjson_body
    assert ratio < 0.75

    frames = wire.decode_all_frames(compact_body)
    batch_frames = [f for f in frames if f.ftype == wire.FRAME_BATCH]
    done_frames = [f for f in frames if f.ftype == wire.FRAME_DONE]
    assert len(batch_frames) == (len(tokens) + bs - 1) // bs == 21
    assert len(done_frames) == 1
    logits_frames = [f for f in batch_frames if f.flags & wire.FLAG_FINAL_LOGITS]
    assert len(logits_frames) == 1  # exactly one prompt-last logits copy
    # The single logits copy is on the LAST batch.
    assert logits_frames[0].seq == len(batch_frames) - 1

    # And the compact KV/logits decode to the same greedy continuation.
    decoded_cache = KVCache(model.cfg)
    last_logits = None
    for f in batch_frames:
        ks, vs, lg = wire.parse_batch_payload(f)
        decoded_cache.append_chunk(ks, vs)
        if lg is not None:
            last_logits = lg
    assert decoded_cache.length == len(tokens)

    ids_compact_wire = greedy_decode(model, last_logits, decoded_cache, 24)
    ref_ids, _ = greedy_generate(model, tokens, 24, batch_size=bs)
    assert ids_compact_wire == ref_ids


# ------------------------------------------------------- client + orchestrator
class _ChunkedByteStream(httpx.AsyncByteStream):
    """Async byte stream yielding fixed chunks (simulates TCP split/merge)."""

    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            if chunk:
                yield chunk


def _adversarial_chunks(body: bytes, pattern: list[int]) -> list[bytes]:
    chunks: list[bytes] = []
    i = 0
    p = 0
    while i < len(body):
        size = pattern[p % len(pattern)]
        p += 1
        chunks.append(body[i : i + size])
        i += size
    return chunks


def test_compact_chunked_stream_full_handoff_bytes_and_one_request(model: CausalLM):
    tokens = list(range(4, 52))  # 48 tokens -> 6 batches
    body = _build_compact_body(model, tokens, 8)
    chunks = _adversarial_chunks(body, [1, 7, 13, 64, 3, 256, 1])
    assert len(chunks) > 6  # many segment boundaries

    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        return httpx.Response(
            200,
            headers={"content-type": wire.CONTENT_TYPE_HEADER},
            stream=_ChunkedByteStream(chunks),
        )

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://prefill") as client:
            stream_factory = lambda payload: HttpPrefillStream(client, payload)
            params = CompletionParams(
                tokens=tokens,
                max_new_tokens=16,
                prefill_wait_ms=5000,
                batch_size=8,
                prefill_format="compact",
            )
            result = await run_completion(
                model=model,
                tokenizer=DEFAULT_TOKENIZER,
                params=params,
                stream_factory=stream_factory,
            )
            return result

    result = asyncio.run(scenario())

    assert len(seen_payloads) == 1  # exactly one remote prefill request
    assert seen_payloads[0]["wire_format"] == "compact"
    assert result.status == "handoff_complete"
    assert result.prefill_format == "compact"
    assert result.prefill_bytes_read == len(body)  # every raw body octet counted
    assert result.reused_prompt_tokens == 48
    assert result.recomputed_prompt_tokens == 0
    assert result.batches_received == 6
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_half_batch_bytes_counted_and_prefix_takeover(model: CausalLM):
    tokens = list(range(4, 44))  # 40 tokens -> 5 batches
    body = _build_compact_body(model, tokens, 8)
    first_frame_len = wire.try_parse_frame(body).total_len
    # Complete batch 0 plus only 40 bytes of batch 1 (a "half batch").
    cut = first_frame_len + 40
    assert cut < len(body)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": wire.CONTENT_TYPE_HEADER},
            stream=_ChunkedByteStream([body[:cut]]),
        )

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://prefill") as client:
            stream_factory = lambda payload: HttpPrefillStream(client, payload)
            params = CompletionParams(
                tokens=tokens, max_new_tokens=16, prefill_wait_ms=5000,
                batch_size=8, prefill_format="compact",
            )
            return await run_completion(
                model=model, tokenizer=DEFAULT_TOKENIZER, params=params,
                stream_factory=stream_factory,
            )

    result = asyncio.run(scenario())

    assert result.status == "takeover_disconnect"
    assert "partial frame" in (result.prefill_error or "")
    assert result.prefill_format == "compact"
    # The half-batch bytes were read and counted.
    assert result.prefill_bytes_read == cut
    assert result.prefill_bytes_read > first_frame_len
    # Batch 0 (8 tokens) is the usable contiguous prefix; suffix recomputed.
    assert result.batches_received == 1
    assert result.reused_prompt_tokens == 8
    assert result.recomputed_prompt_tokens == 32
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_old_ndjson_peer_used_directly_with_one_request(model: CausalLM):
    """A prefill end that only speaks NDJSON ignores the compact offer."""
    tokens = list(range(4, 44))  # 40 tokens
    ndjson_body = _build_ndjson_body(model, tokens, 8)
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen.append(payload)
        # Old server: no wire_format handling, always NDJSON.
        return httpx.Response(
            200,
            headers={"content-type": "application/x-ndjson; charset=utf-8"},
            content=ndjson_body,
        )

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://prefill") as client:
            stream_factory = lambda payload: HttpPrefillStream(client, payload)
            # Caller prefers compact; negotiation must transparently use NDJSON.
            params = CompletionParams(
                tokens=tokens, max_new_tokens=16, prefill_wait_ms=5000,
                batch_size=8, prefill_format="compact",
            )
            return await run_completion(
                model=model, tokenizer=DEFAULT_TOKENIZER, params=params,
                stream_factory=stream_factory,
            )

    result = asyncio.run(scenario())

    assert len(seen) == 1
    assert seen[0]["wire_format"] == "compact"  # offer was made...
    assert result.prefill_format == "ndjson"  # ...but the old peer answered NDJSON
    assert result.prefill_bytes_read == len(ndjson_body)
    assert result.status == "handoff_complete"
    assert result.reused_prompt_tokens == 40
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_forced_ndjson_client_reads_ndjson_with_byte_count(model: CausalLM):
    tokens = list(range(4, 20))  # 16 tokens, 2 batches
    ndjson_body = _build_ndjson_body(model, tokens, 8)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["wire_format"] == "ndjson"
        return httpx.Response(
            200,
            headers={"content-type": "application/x-ndjson; charset=utf-8"},
            stream=_ChunkedByteStream(_adversarial_chunks(ndjson_body, [2, 5, 100])),
        )

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://prefill") as client:
            stream_factory = lambda payload: HttpPrefillStream(client, payload)
            params = CompletionParams(
                tokens=tokens, max_new_tokens=8, prefill_wait_ms=5000,
                batch_size=8, prefill_format="ndjson",
            )
            return await run_completion(
                model=model, tokenizer=DEFAULT_TOKENIZER, params=params,
                stream_factory=stream_factory,
            )

    result = asyncio.run(scenario())
    assert result.prefill_format == "ndjson"
    assert result.prefill_bytes_read == len(ndjson_body)
    assert result.status == "handoff_complete"
    ref, _ = greedy_generate(model, tokens, 8, batch_size=8)
    assert result.continuation_token_ids == ref
