"""
MiniMax M3 LLM client — BACK-COMPAT SHIM.

MiniMax M3 now rides the exact same client and call path as GLM 5.3:
opencode_client.py is the single unified OpenCode-gateway implementation
(streaming, retry, auto-continue chaining, inline <think> filtering —
identical for both providers; only the model name differs, and the client
sends each model family its expected reasoning field shape).

This module keeps the historical names (`NvidiaResult`,
`nvidia_chat_stream_controlled`, the constants) so older imports and
deployments keep working, but every call simply delegates to the unified
`opencode_chat_stream_controlled`. The per-call 16,384-token cap +
auto-continue (up to 8 calls, ~131K effective output) and the <think>
stream filtering all happen inside the unified client now.

Key resolution (legacy behavior preserved): prefers OPENCODE_API_KEY and
falls back to NVIDIA_NIM_API_KEY for deployments that predate the move to
the OpenCode gateway.

Gateway: https://opencode.ai/zen/go/v1/chat/completions
Model:   minimax-m3 (MiniMax M3 reasoning model; replaced gpt-oss-20b 2026-11-29)
"""

from __future__ import annotations

import os
from typing import Callable, Optional

from opencode_client import (
    OPENCODE_GATEWAY as NVIDIA_GATEWAY,  # noqa: F401  (historical name kept)
    MODEL_MAX_TOKENS_CAP,
    DEFAULT_MAX_CONTINUATIONS,
    CONTINUE_USER_PROMPT,  # noqa: F401  (re-exported for legacy callers)
    OpenCodeResult,
    is_retryable_error,  # noqa: F401  (re-exported for legacy callers)
    opencode_chat_stream_controlled,
    strip_think_blocks,  # noqa: F401  (re-exported for legacy callers)
    ThinkStreamFilter,  # noqa: F401  (re-exported for legacy callers)
)

NVIDIA_DEFAULT_MODEL = "minimax-m3"
NVIDIA_DEFAULT_TIMEOUT_S = 55.0
NVIDIA_DEFAULT_TEMPERATURE = 0.5
NVIDIA_DEFAULT_TOP_P = 1.0

# Historical alias — the unified client's per-call cap.
NVIDIA_MODEL_MAX_TOKENS_CAP = MODEL_MAX_TOKENS_CAP

# Historical result type — same fields as OpenCodeResult (content, reasoning,
# model, elapsed_ms, attempts, continuations, truncated).
NvidiaResult = OpenCodeResult


def nvidia_chat_stream_controlled(
    *,
    messages: list[dict],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = NVIDIA_DEFAULT_TEMPERATURE,
    top_p: float = NVIDIA_DEFAULT_TOP_P,
    max_tokens: int = MODEL_MAX_TOKENS_CAP,
    timeout_s: float = NVIDIA_DEFAULT_TIMEOUT_S,
    max_retries: int = 1,
    max_continuations: int = DEFAULT_MAX_CONTINUATIONS,
    on_log: Optional[Callable[[str], None]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
) -> NvidiaResult:
    """Controlled, logged, time-bounded chat completion — MiniMax M3 flavor.

    Pure delegation to the unified opencode_chat_stream_controlled: MiniMax
    M3 behaves IDENTICALLY to GLM 5.3 (same streaming, retry, auto-continue,
    <think> filtering); only the model name and the reasoning field shape
    (reasoning:{enabled:false} vs reasoning_effort:'low') differ, and the
    unified client handles that automatically from the model name.
    """
    # Legacy key resolution: prefer OPENCODE_API_KEY, fall back to the
    # historical NVIDIA_NIM_API_KEY for older deployments.
    api_key = api_key or os.getenv("OPENCODE_API_KEY", "") or os.getenv("NVIDIA_NIM_API_KEY", "")
    model = model or NVIDIA_DEFAULT_MODEL

    # Strip a litellm provider prefix if a caller still passes one (legacy
    # "nvidia_nim/..." values from the gpt-oss days) — we call the gateway
    # directly, not via litellm.
    if model.startswith("nvidia_nim/"):
        model = model[len("nvidia_nim/"):]

    return opencode_chat_stream_controlled(
        messages=messages,
        api_key=api_key,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        max_retries=max_retries,
        max_continuations=max_continuations,
        on_log=on_log,
        on_chunk=on_chunk,
    )


__all__ = [
    "NVIDIA_GATEWAY",
    "NVIDIA_DEFAULT_MODEL",
    "NVIDIA_MODEL_MAX_TOKENS_CAP",
    "MODEL_MAX_TOKENS_CAP",
    "DEFAULT_MAX_CONTINUATIONS",
    "CONTINUE_USER_PROMPT",
    "NvidiaResult",
    "is_retryable_error",
    "nvidia_chat_stream_controlled",
    "strip_think_blocks",
    "ThinkStreamFilter",
]
