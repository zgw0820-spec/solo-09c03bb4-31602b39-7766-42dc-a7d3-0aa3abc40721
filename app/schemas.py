"""Pydantic request/response schemas shared by the two HTTP services."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from . import config
from .wire import FORMAT_AUTO, normalize_requested_format


class PrefillOptions(BaseModel):
    """Demo / fault-injection knobs forwarded to the prefill process.

    These exist so the shipped examples can reproduce the delayed-tail and
    transport-drop handoff paths deterministically-ish.  They are optional
    and default to a fast, fault-free prefill.
    """

    interval_ms: float = Field(
        0.0, ge=0, le=10_000, description="Sleep before each batch after the first."
    )
    tail_delay_ms: float = Field(
        0.0, ge=0, le=60_000, description="Extra delay before the final batch."
    )
    disconnect_after_batches: int | None = Field(
        None,
        ge=0,
        le=10_000,
        description="If set, prefill closes the stream after emitting this many batches.",
    )
    drop_done_after_last: bool = Field(
        False,
        description=(
            "If true, emit every batch (including the final one with the single "
            "prompt-last logits in compact mode) and then close without a terminal "
            "done/end frame, exercising last-batch-complete handoff."
        ),
    )


class CompleteRequest(BaseModel):
    """Public ``POST /complete`` contract."""

    tokens: list[int] | None = Field(
        None,
        description="Prompt token ids (the canonical input). At least one of "
        "``tokens`` or ``text`` must be supplied.",
    )
    text: str | None = Field(
        None, description="Convenience Chinese text encoded with the fixed tokenizer."
    )
    max_new_tokens: int = Field(
        32, ge=1, le=config.MAX_NEW_TOKENS, description="Continuation step count."
    )
    prefill_wait_ms: float = Field(
        1000.0,
        ge=0,
        le=config.MAX_WAIT_MS,
        description="Upper bound on waiting for the full prefill KV state.",
    )
    batch_size: int = Field(
        8, ge=1, le=config.MAX_BATCH_SIZE, description="KV batch size used by prefill."
    )
    eos_token_id: int | None = Field(None, ge=0, description="Optional stop token id.")
    request_id: str | None = Field(None, max_length=128)
    prefill_format: str = Field(
        FORMAT_AUTO,
        description=(
            "Prefill wire format selector (the request also accepts the "
            "aliases 'wire_format' and 'format'): 'auto' (default; offer the "
            "compact kvcompact-1 binary stream and transparently use NDJSON if "
            "the prefill end is old), 'compact' (request compact; an old NDJSON "
            "peer is still detected), or 'ndjson' (force the original base64 "
            "NDJSON for comparison)."
        ),
    )
    prefill_options: PrefillOptions = Field(default_factory=PrefillOptions)

    @model_validator(mode="before")
    @classmethod
    def _accept_format_aliases(cls, data: Any) -> Any:
        # Callers may spell the selector as ``wire_format`` or ``format``;
        # the canonical ``prefill_format`` key always wins when present.
        if isinstance(data, dict):
            for alias in ("prefill_format", "wire_format", "format"):
                if alias in data and data[alias] is not None and str(data[alias]).strip():
                    if alias != "prefill_format":
                        data = {**data, "prefill_format": data[alias]}
                    break
        return data

    @field_validator("prefill_format")
    @classmethod
    def _normalize_format(cls, value: str) -> str:
        return normalize_requested_format(value)


class PrefillStreamRequest(BaseModel):
    """Internal ``POST /prefill/stream`` contract."""

    request_id: str
    tokens: list[int] = Field(min_length=1, max_length=config.MAX_PROMPT_TOKENS)
    batch_size: int = Field(8, ge=1, le=config.MAX_BATCH_SIZE)
    interval_ms: float = Field(0.0, ge=0, le=10_000)
    tail_delay_ms: float = Field(0.0, ge=0, le=60_000)
    disconnect_after_batches: int | None = Field(None, ge=0, le=10_000)
    drop_done_after_last: bool = False
    # Old decode ends omit this field and get the original NDJSON stream.
    wire_format: Literal["ndjson", "compact"] = "ndjson"


StatusKind = Literal[
    "handoff_complete",
    "takeover_timeout",
    "takeover_disconnect",
]


class CompleteResponse(BaseModel):
    request_id: str
    status: StatusKind
    status_message: str
    prompt_tokens: int
    reused_prompt_tokens: int
    recomputed_prompt_tokens: int
    batches_received: int
    batches_expected: int
    late_batches_ignored: int
    prefill_wait_cap_ms: float
    decision_elapsed_ms: float
    total_elapsed_ms: float
    max_new_tokens: int
    continuation_token_ids: list[int]
    continuation_text: str
    text_unknown_chars: int = 0
    prefill_error: str | None = None
    # Actual upstream prefill wire format after in-band negotiation
    # ("compact" = kvcompact-1 binary, "ndjson" = original base64 NDJSON).
    prefill_format: str = "ndjson"
    # Raw response-body octets read from the prefill stream by the decode end;
    # bytes of a partially received batch at timeout/break are included.
    prefill_bytes_read: int = 0
    # Compatibility aliases carrying the same two values.
    wire_format: str | None = None
    bytes_read: int | None = None
    raw_response_bytes: int | None = None
    prefill_response_bytes: int | None = None
    model: dict
