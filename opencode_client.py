"""
OpenCode LLM client — the SINGLE unified streaming client for every provider
in this app (GLM 5.3 and MiniMax M3 alike).

Python port of `src/lib/brain/opencode.ts` from zazikant/tradingview-notes-app
(the GLM-5.3 reference implementation), extended with the auto-continue loop
and inline <think> filtering ported from the MiniMax client so that BOTH
providers behave identically: same gateway, same streaming, same retry,
same continuation chaining, same chain-of-thought hygiene. The provider
toggle in app.py only changes the model name — nothing else.

Required env vars:
    OPENCODE_API_KEY   — your OpenCode API key (from https://opencode.ai/)

Gateway: https://opencode.ai/zen/go/v1/chat/completions
Models:  glm-5.3    (GLM 5.3 thinking model — default provider)
         minimax-m3 (MiniMax M3 reasoning model — toggle on demand)

Model-aware request body (the ONLY per-model difference; the gateway
rejects the wrong shape):
    glm-*     → reasoning_effort:'low'  (GLM 5.3 is a thinking-only model;
                keeps reasoning overhead minimal while ensuring the final
                answer lands in `content`. Do NOT combine with
                thinking:{type:"disabled"} — the gateway rejects it.)
    minimax-* → reasoning:{enabled:false} (MiniMax M3 is a reasoning model
                with a toggle, no effort levels — reasoning_effort would be
                ignored. The gateway does not honor the toggle reliably, so
                ThinkStreamFilter strips the inline <think> from the stream.)

CRITICAL: both models emit chain-of-thought. GLM 5.3 does it via a separate
`reasoning_content` channel; minimax-m3 does it INLINE in content wrapped in
<think>...</think>. ThinkStreamFilter handles the inline variant for every
model (a no-op for GLM), so live chunks and accumulated content stay clean
for both providers.

Auto-continue (ported from nvidia_client.py):
    When finish_reason === 'length' the output was truncated at max_tokens.
    The client automatically sends another call with the partial output
    appended as an assistant message + a generic "continue from where you
    left off" prompt, then concatenates. Per-call cap is 16,384 tokens;
    with 7 continuation rounds (8 total calls) that is ~131K tokens of
    effective output capacity — for BOTH providers.
    Think-only/empty rounds (max_tokens exhausted mid-thought) are retried
    with a fresh call while rounds remain — chain-of-thought is never
    surfaced as content. Only when every round fails does the accumulated
    reasoning degrade into the content fallback (legacy GLM behavior).

Retry / rate-handling (port from nvidia.ts:52-61):
    Retryable HTTP:   429, 500, 502, 503, 504
    Retryable codes:  ECONNRESET, ETIMEDOUT, UND_ERR_CONNECT_TIMEOUT
    Retryable names:  APIConnectionError, APITimeoutError, ConnectionError
    Per-call timeout: 55s (Streamlit Cloud caps free apps around 60s)
    Max attempts:     1 per round (pipeline-level retry handles additional)
    Backoff:          500ms × attempt
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Callable, List, Optional

import requests

OPENCODE_GATEWAY = "https://opencode.ai/zen/go/v1/chat/completions"
OPENCODE_DEFAULT_MODEL = "glm-5.3"
OPENCODE_DEFAULT_TIMEOUT_S = 55.0
OPENCODE_DEFAULT_TEMPERATURE = 0.7
OPENCODE_DEFAULT_MAX_TOKENS = 2048
OPENCODE_DEFAULT_TOP_P = 1.0

# Per-call output-token cap. The auto-continue loop chains multiple calls
# to produce longer outputs transparently — for BOTH model families.
# FAMILY-AWARE: GLM 5.3 is proven at 16,384/call (PRD modes generate
# document-scale output through it); MiniMax M3 is proven at 8,192/call
# (the image/video path). Requesting 16,384 from minimax-m3 is the one
# parameter combination never exercised successfully — the only difference
# between MiniMax PRD (broken) and MiniMax image (working) — so each
# family clamps to its own proven ceiling and the auto-continue chain
# provides the effective length:
#   glm-5.3    → 8 × 16,384 ≈ 131K output tokens
#   minimax-m3 → 8 ×  8,192 ≈  65K output tokens (32k-token specs fit)
MODEL_MAX_TOKENS_CAP = 16384
MINIMAX_MAX_TOKENS_CAP = 8192


def _max_tokens_cap_for(model: str) -> int:
    """Family-aware per-call ceiling (glm-* 16,384 / minimax-* 8,192)."""
    return MINIMAX_MAX_TOKENS_CAP if _is_minimax(model) else MODEL_MAX_TOKENS_CAP

# Max auto-continue rounds when the model returns finish_reason === 'length'.
# 7 rounds gives 8 total calls × 16,384 tokens = ~131K tokens of effective
# output capacity.
DEFAULT_MAX_CONTINUATIONS = 7

# Generic continuation prompt used when the model returns finish_reason:'length'.
# This does NOT modify the caller's system/user prompts — it's a fixed
# instruction appended only when a continuation round is needed. Works for
# both free-form text AND structured output: the model sees its partial
# output in the assistant message and continues from exactly where it left off.
CONTINUE_USER_PROMPT = (
    "Continue your previous response from exactly where you left off. "
    "Do not repeat any text you have already produced. "
    "Do not add any preamble, acknowledgements, or summary — "
    "output only the continuation."
)


@dataclass
class OpenCodeResult:
    content: str
    reasoning: str
    model: str
    elapsed_ms: int
    attempts: int
    # Number of continuation rounds that were triggered (0 if the model
    # finished in one call).
    continuations: int = 0
    # True if the model exhausted all continuations and is STILL truncated.
    truncated: bool = False


# ─── Retry classification (port of nvidia.ts:52-61) ──────────────────────────
_RETRYABLE_HTTP = {429, 500, 502, 503, 504}
_RETRYABLE_CODES = {"ECONNRESET", "ETIMEDOUT", "UND_ERR_CONNECT_TIMEOUT"}
_RETRYABLE_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectionError"}


def is_retryable_error(err: Exception) -> bool:
    """True iff the error is a transient/rate-limit hiccup worth retrying."""
    status = getattr(err, "status", None) or getattr(err, "status_code", None) or 0
    if status in _RETRYABLE_HTTP:
        return True
    code = getattr(err, "code", None)
    if code in _RETRYABLE_CODES:
        return True
    cls_name = type(err).__name__
    if cls_name in _RETRYABLE_NAMES:
        return True
    msg = (str(err) or "").lower()
    return any(s in msg for s in ("timeout", "rate limit", "too many requests", "econnreset"))


def _new_session_id() -> str:
    """Per-call UUID required by the OpenCode gateway for session routing."""
    return str(uuid.uuid4())


def _is_minimax(model: str) -> bool:
    """True for MiniMax-family models (inline <think>, toggle-style reasoning)."""
    return model.lower().startswith("minimax")


# ─── Inline <think> filtering (ported from nvidia_client.py) ─────────────────
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _partial_tag_len(s: str, tag: str) -> int:
    """Length of the longest suffix of `s` that is a proper prefix of `tag`."""
    max_len = min(len(tag) - 1, len(s))
    for i in range(max_len, 0, -1):
        if s.endswith(tag[:i]):
            return i
    return 0


def strip_think_blocks(text: str) -> str:
    """Strip MiniMax-style inline chain-of-thought from assembled model output.

    (See ThinkStreamFilter — the stream filter is the primary defense; this
    is the final-pass cleanup.) An unclosed <think> (truncated mid-reasoning)
    yields "" — callers treat that as empty content / an empty round.
    """
    if "<think>" not in text:
        return text
    text = re.sub(r"<think>[\s\S]*?</think>\s*", "", text)
    text = re.sub(r"<think>[\s\S]*$", "", text)
    return text.strip()


class ThinkStreamFilter:
    """Stateful stream filter that removes inline chain-of-thought
    (<think>...</think>) from the token stream AS IT ARRIVES, so live chunks
    never show reasoning text. Needed for minimax-m3, whose reasoning toggle
    is NOT reliably honored by the gateway (verified live 2026-11-29: 5/5
    probe runs still emitted <think>). Applied to every model — a no-op for
    GLM 5.3, which emits its reasoning on the separate reasoning_content
    channel instead.

    Handles tags split across chunks by holding back a short suffix that
    could be a partial tag, and swallows the whitespace between </think> and
    the answer even when it arrives in separate chunks. If the stream ends
    inside an unterminated <think>, everything held is reasoning and flush()
    drops it — the empty-round retry then kicks in.
    """

    def __init__(self, content_parts: List[str], on_chunk: Optional[Callable[[str], None]] = None):
        self._content_parts = content_parts
        self._on_chunk = on_chunk
        self._buf = ""
        self._in_think = False
        # True right after a </think> close — swallow leading whitespace.
        self._swallow_ws = False

    def push(self, text: str) -> None:
        self._buf += text
        out: List[str] = []
        while True:
            if not self._in_think:
                if self._swallow_ws:
                    # Model emits "</think>\n\nanswer" — drop the whitespace
                    # between the close tag and the answer, even across
                    # chunk boundaries.
                    self._buf = self._buf.lstrip()
                    if not self._buf:
                        break
                    self._swallow_ws = False
                open_idx = self._buf.find(_THINK_OPEN)
                if open_idx == -1:
                    hold = _partial_tag_len(self._buf, _THINK_OPEN)
                    if hold:
                        out.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    break
                out.append(self._buf[:open_idx])
                self._buf = self._buf[open_idx + len(_THINK_OPEN):]
                self._in_think = True
            else:
                close_idx = self._buf.find(_THINK_CLOSE)
                if close_idx == -1:
                    hold = _partial_tag_len(self._buf, _THINK_CLOSE)
                    self._buf = self._buf[-hold:] if hold else ""
                    break
                self._buf = self._buf[close_idx + len(_THINK_CLOSE):]
                self._in_think = False
                self._swallow_ws = True
        piece = "".join(out)
        if piece:
            self._content_parts.append(piece)
            if self._on_chunk:
                self._on_chunk(piece)

    def flush(self) -> str:
        """Call when the upstream stream ends. Returns final visible text
        ("" if it was all reasoning)."""
        rest = "" if (self._in_think or self._swallow_ws) else self._buf
        self._buf = ""
        return rest


def _parse_sse_line(
    line: str,
    content_parts: list[str],
    reasoning_parts: list[str],
    think_filter: Optional[ThinkStreamFilter] = None,
) -> Optional[str]:
    """Parse one SSE `data: ...` line.

    Returns:
        'done'        — if the line is [DONE] (stream end sentinel)
        'length'      — if finish_reason === 'length' (truncated)
        'stop'        — if finish_reason === 'stop' (natural end)
        None          — if the line is a delta chunk (content/reasoning appended)
    """
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return "done"
    try:
        event = json.loads(payload)
    except json.JSONDecodeError:
        # Partial JSON across chunks — will be retried on the next read
        return None
    choice = (event.get("choices") or [{}])[0]
    delta = choice.get("delta") or {}
    if isinstance(delta.get("content"), str) and delta["content"]:
        if think_filter is not None:
            # Route through the <think> filter — clean text is appended to
            # content_parts (and streamed via on_chunk) by the filter itself.
            think_filter.push(delta["content"])
        else:
            content_parts.append(delta["content"])
    if isinstance(delta.get("reasoning_content"), str):
        reasoning_parts.append(delta["reasoning_content"])
    # Capture finish_reason — this is the key field that drives auto-continue.
    finish_reason = choice.get("finish_reason")
    if finish_reason:
        return finish_reason
    return None


def _stream_once(
    *,
    messages: list[dict],
    model: str,
    api_key: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout_s: float,
    on_log: Optional[Callable[[str], None]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
) -> tuple[list[str], list[str], int, Optional[str]]:
    """Make a single streaming chat-completion call.

    Returns (content_parts, reasoning_parts, ttfb_ms, finish_reason).
    Raises requests.HTTPError for non-2xx, requests.exceptions.Timeout on timeout.
    """
    # Cap max_tokens at the FAMILY per-call cap — auto-continue handles
    # anything longer by chaining calls (glm-* 16,384 / minimax-* 8,192).
    effective_max_tokens = min(max_tokens, _max_tokens_cap_for(model))
    session_id = _new_session_id()
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/event-stream",
        # OpenCode go gateway: every request must carry an x-opencode-session
        # UUID for request routing (HTTP 400 MissingSessionID without it).
        "x-opencode-session": session_id,
    }
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": effective_max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
    }
    # The ONLY per-model difference in the whole client: the reasoning field
    # shape the gateway expects for each model family.
    if _is_minimax(model):
        # MiniMax M3 is a reasoning model with a TOGGLE (catalog metadata:
        # reasoning {toggle:true}, no effort levels) — reasoning_effort is
        # IGNORED for it. The toggle turns the chain-of-thought off, but the
        # gateway does not honor it reliably, so ThinkStreamFilter strips it
        # from the stream as well.
        body["reasoning"] = {"enabled": False}
    else:
        # GLM 5.3 is a thinking-only model. We MUST send reasoning_effort:'low'
        # to keep the reasoning overhead minimal while still ensuring the final
        # answer lands in `content`. Do NOT combine with thinking:{type:
        # "disabled"} — the gateway rejects the combination.
        body["reasoning_effort"] = "low"
    if on_log:
        on_log(
            f"[opencode] start  model={model} max_tokens={effective_max_tokens} "
            f"temp={temperature} top_p={top_p} timeout={timeout_s}s session={session_id[:8]}"
        )

    t0 = time.time()
    response = requests.post(
        OPENCODE_GATEWAY,
        headers=headers,
        json=body,
        stream=True,
        timeout=timeout_s,
    )
    if not response.ok:
        # Surface status code on the exception so is_retryable_error() can see it
        err = requests.HTTPError(
            f"OpenCode API error ({response.status_code}): {response.text[:300]}",
            response=response,
        )
        err.status = response.status_code  # type: ignore[attr-defined]
        raise err
    if response.raw is None:
        raise RuntimeError("OpenCode API returned no response body")

    ttfb_ms: Optional[int] = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: Optional[str] = None

    # Filter inline <think> chain-of-thought out of the LIVE chunk stream for
    # every model (no-op for GLM 5.3 — its reasoning arrives on the separate
    # reasoning_content channel, never wrapped in <think>). The filter appends
    # clean text to content_parts and fires on_chunk itself (once per clean
    # piece) so live UI updates stay streaming.
    think_filter = ThinkStreamFilter(content_parts, on_chunk)

    for raw_line in response.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        if ttfb_ms is None:
            ttfb_ms = int((time.time() - t0) * 1000)
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        result = _parse_sse_line(line, content_parts, reasoning_parts, think_filter)
        if result == "done":
            break
        elif result and result != "stop":
            # finish_reason captured (e.g. 'length', 'content_filter')
            finish_reason = result

    # Flush the think filter — returns any held-back visible text (e.g. a
    # partial-tag suffix). An unterminated <think> yields "".
    tail = think_filter.flush()
    if tail:
        content_parts.append(tail)
        if on_chunk:
            on_chunk(tail)

    return content_parts, reasoning_parts, ttfb_ms or 0, finish_reason


def opencode_chat_stream_controlled(
    *,
    messages: list[dict],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = OPENCODE_DEFAULT_TEMPERATURE,
    top_p: float = OPENCODE_DEFAULT_TOP_P,
    max_tokens: int = OPENCODE_DEFAULT_MAX_TOKENS,
    timeout_s: float = OPENCODE_DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = None,
    max_retries: int = 1,
    max_continuations: int = DEFAULT_MAX_CONTINUATIONS,
    on_log: Optional[Callable[[str], None]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
) -> OpenCodeResult:
    """Controlled, logged, time-bounded chat completion with retry + auto-continue.

    The single unified entry point for BOTH providers (GLM 5.3 and MiniMax
    M3). Returns OpenCodeResult with full content + reasoning + timing
    metadata.

    Auto-continue behavior:
        When the model returns `finish_reason: "length"`, it means the output
        was truncated at max_tokens mid-generation. Instead of returning a
        truncated response, we automatically send another call with the partial
        output appended as an assistant message + a generic "continue from
        where you left off" user prompt, then concatenate. The caller sees
        continuous content with no visible boundary between the original call
        and continuation(s). Capped at max_continuations (default 7) to
        achieve ~131K tokens of effective output capacity.

    Wall-clock guard:
        `timeout_s` bounds only the GAP between stream bytes (requests read
        timeout), so a slowly trickling stream can run arbitrarily long —
        and the auto-continue chain multiplies that into an unbounded hang
        (observed with MiniMax M3 PRD modes: inline reasoning saturates
        every round, each round streams for minutes, the UI shows "under
        processing" forever). `total_timeout_s` bounds the WHOLE chain:
        once expired, no new round starts and everything accumulated so far
        is returned (truncated=True). None = unbounded (legacy behavior).

    The reasoning emitted by either model is accumulated internally but NEVER
    streamed to the user (it's chain-of-thought scratchpad — GLM's via the
    reasoning_content channel, MiniMax's filtered out of the inline stream).
    Think-only/empty rounds are retried with a fresh call while rounds remain;
    if every round still produces reasoning but no answer, the reasoning is
    returned as a degraded content fallback (legacy GLM behavior).
    """
    api_key = api_key or os.getenv("OPENCODE_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENCODE_API_KEY env var is not set. Add it in the Streamlit sidebar."
        )
    model = model or OPENCODE_DEFAULT_MODEL
    call_start = time.time()

    # Accumulate across the original call + any continuation rounds.
    full_content_parts: list[str] = []
    full_reasoning_parts: list[str] = []
    attempts_used = 0
    continuations = 0
    still_truncated = False
    last_err: Optional[Exception] = None

    # The messages array may grow across continuation rounds: each round
    # appends the assistant's partial output + the generic continue prompt.
    round_messages = list(messages)

    # Loop: original call (round 0) + up to max_continuations continuation rounds.
    for round_idx in range(max_continuations + 1):
        # ─── Wall-clock guard (checked before starting each new round) ───
        # Round 0 always runs; continuations only start while the whole-
        # chain budget allows. A stalled-but-trickling stream can no longer
        # hang the caller for an unbounded number of rounds.
        if (
            total_timeout_s is not None
            and round_idx > 0
            and (time.time() - call_start) >= total_timeout_s
        ):
            still_truncated = True
            if on_log:
                on_log(
                    f"[opencode] WALL-CLOCK BUDGET {total_timeout_s:.0f}s reached "
                    f"at round={round_idx} — returning best-so-far "
                    f"({len(''.join(full_content_parts))} chars)"
                )
            break
        round_content_parts: list[str] = []
        round_reasoning_parts: list[str] = []
        round_finish_reason: Optional[str] = None
        round_success = False

        # ─── Per-round retry loop (handles transient errors) ───────────
        for attempt in range(1, max_retries + 1):
            try:
                content_parts, reasoning_parts, ttfb_ms, finish_reason = _stream_once(
                    messages=round_messages,
                    model=model,
                    api_key=api_key,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                    on_log=on_log,
                    on_chunk=on_chunk,
                )
                attempts_used += 1
                round_content_parts = content_parts
                round_reasoning_parts = reasoning_parts
                round_finish_reason = finish_reason
                round_success = True

                elapsed_ms = int((time.time() - call_start) * 1000)
                round_content = "".join(round_content_parts)
                total_so_far = len("".join(full_content_parts)) + len(round_content)
                if on_log:
                    on_log(
                        f"[opencode] round={round_idx} done  ttfb={ttfb_ms}ms "
                        f"elapsed={elapsed_ms}ms content_chars={len(round_content)} "
                        f"(total={total_so_far}) finish_reason={round_finish_reason or 'n/a'}"
                    )
                break  # success — exit retry loop, move to continuation check
            except Exception as e:
                elapsed_ms = int((time.time() - call_start) * 1000)
                last_err = e
                err_name = type(e).__name__
                if err_name == "Timeout" or "timeout" in str(e).lower():
                    if on_log:
                        on_log(
                            f"[opencode] TIMEOUT round={round_idx} attempt={attempt} "
                            f"after {timeout_s}s"
                        )
                else:
                    if on_log:
                        on_log(
                            f"[opencode] ERROR round={round_idx} attempt={attempt} "
                            f"after {elapsed_ms}ms: {err_name}: {str(e)[:200]}"
                        )
                # Non-retryable errors surface immediately.
                if not is_retryable_error(e):
                    if round_idx == 0:
                        raise  # no content at all — surface the error
                    break  # we have partial content — fall through to truncated return
                if attempt < max_retries:
                    backoff_ms = 500 * attempt
                    if on_log:
                        on_log(
                            f"[opencode] retry backing off {backoff_ms}ms "
                            f"before attempt {attempt + 1}"
                        )
                    time.sleep(backoff_ms / 1000)

        if not round_success:
            # Round failed — if this is round 0, throw the error (no content at all).
            # If we already have partial content from earlier rounds, return it
            # with truncated=True so the caller knows the output is incomplete.
            if round_idx == 0:
                elapsed_ms = int((time.time() - call_start) * 1000)
                raise RuntimeError(
                    f"OpenCode call failed after {max_retries} attempts ({elapsed_ms}ms): "
                    f"{type(last_err).__name__ if last_err else 'unknown'}: {last_err}"
                )
            still_truncated = True
            if on_log:
                on_log(
                    f"[opencode] TRUNCATED at round {round_idx} — upstream error "
                    f"after {continuations} continuation(s)"
                )
            break

        # Accumulate content/reasoning across rounds.
        full_content_parts.extend(round_content_parts)
        full_reasoning_parts.extend(round_reasoning_parts)

        round_content = "".join(round_content_parts)

        # Models occasionally emit ONLY chain-of-thought (GLM: reasoning on a
        # separate channel with no content; MiniMax: a <think> block the
        # filter stripped → empty content) when max_tokens is exhausted
        # mid-thought. That is not something to "continue" — there is no
        # partial output to resume from. Retry with a fresh call while rounds
        # remain (mirrors the TS clients' empty-round retry); chain-of-thought
        # is never surfaced as content.
        if not round_content and round_idx < max_continuations:
            if on_log:
                on_log(
                    f"[opencode] empty/think-only round={round_idx} "
                    f"(reasoning_chars={len(''.join(round_reasoning_parts))}, "
                    f"finish_reason={round_finish_reason or 'n/a'}) — retrying with a fresh call"
                )
            continue

        if round_finish_reason != "length":
            # Model finished naturally — no continuation needed.
            still_truncated = False
            break

        # finish_reason === 'length' → output was truncated.
        # If we have continuation budget left, append the partial output as
        # an assistant message + the generic continue prompt, and loop again.
        if round_idx >= max_continuations or not round_content:
            still_truncated = True
            if on_log:
                on_log(
                    f"[opencode] TRUNCATED after {round_idx + 1} round(s) — "
                    f"exhausted max_continuations={max_continuations}. Output ends mid-structure."
                )
            break

        continuations += 1
        total_chars = len("".join(full_content_parts))
        if on_log:
            on_log(
                f"[opencode] continue  round={round_idx + 1}/{max_continuations} — "
                f"model hit max_tokens, resuming from char {total_chars}"
            )

        # Build the next round's messages: original + assistant's partial + continue prompt.
        round_messages = list(messages) + [
            {"role": "assistant", "content": round_content},
            {"role": "user", "content": CONTINUE_USER_PROMPT},
        ]

    full_content = "".join(full_content_parts)
    full_reasoning = "".join(full_reasoning_parts)

    # Degraded fallback (legacy GLM behavior): the model produced reasoning
    # but never a finished answer in ANY round (e.g. budget exhausted
    # mid-thought on every retry). Return the reasoning as content rather
    # than failing with nothing.
    if not full_content and full_reasoning:
        full_content = full_reasoning
        if on_chunk:
            on_chunk(full_content)
        if on_log:
            on_log(
                f"[opencode] degraded fallback — no answer produced in any round; "
                f"returning reasoning ({len(full_reasoning)} chars) as content"
            )

    if not full_content:
        elapsed_ms = int((time.time() - call_start) * 1000)
        raise RuntimeError(
            f"OpenCode call produced no content after {attempts_used} attempt(s) "
            f"({elapsed_ms}ms, reasoning_chars={len(full_reasoning)}): "
            f"{type(last_err).__name__ if last_err else 'unknown'}: {last_err}"
        )

    elapsed_ms = int((time.time() - call_start) * 1000)
    if on_log:
        on_log(
            f"[opencode] done   elapsed={elapsed_ms}ms content_chars={len(full_content)} "
            f"reasoning_chars={len(full_reasoning)} attempts={attempts_used} "
            f"continuations={continuations} truncated={still_truncated}"
        )

    return OpenCodeResult(
        content=full_content,
        reasoning=full_reasoning,
        model=model,
        elapsed_ms=elapsed_ms,
        attempts=attempts_used,
        continuations=continuations,
        truncated=still_truncated,
    )


__all__ = [
    "OPENCODE_GATEWAY",
    "OPENCODE_DEFAULT_MODEL",
    "MODEL_MAX_TOKENS_CAP",
    "MINIMAX_MAX_TOKENS_CAP",
    "_max_tokens_cap_for",
    "DEFAULT_MAX_CONTINUATIONS",
    "CONTINUE_USER_PROMPT",
    "OpenCodeResult",
    "is_retryable_error",
    "opencode_chat_stream_controlled",
    "strip_think_blocks",
    "ThinkStreamFilter",
]
